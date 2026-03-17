"""Shared numerical utilities for interval and constrained optimization."""

import warnings
import torch
from interval_analysis import IntervalTensor
from mccormick.mccormick import McCormickTensor, create_mc_tuple
from torch.optim.optimizer import Optimizer

torch.use_deterministic_algorithms(True)
seed = 0
torch.manual_seed(seed)
torch.mps.manual_seed(seed)
from typing import Callable
from functools import partial, reduce
import math
import random
random.seed(15)
import sympy as sp
from interval_analysis import *
be_verbose=False



class LBFGSB(Optimizer):
    """Implements L-BFGS-B algorithm.
    .. warning::
        This optimizer doesn't support per-parameter options and parameter
        groups (there can be only one).

    .. note::
        This is still WIP, the saving/restoring of state dict is not fully implemented.

    Arguments:
        lower_bound (shape equal to parameter vector): parameters > lower_bound
        upper_bound (shape equal to parameter vector): parameters < upper_bound
        max_iter (int): maximal number of iterations per optimization step
            (default: 10)
        tolerance_grad (float): termination tolerance on first order optimality
            (default: 1e-5).
        tolerance_change (float): termination tolerance on function
            value/parameter changes (default: 1e-20).
        history_size (int): update history size (default: 7).
        batch_mode: True for stochastic version (default: False)
        cost_use_gradient: set this to True when the cost function also needs the gradient, for example in TV (total variation) regularization. (default: False)

    Example:
    ------
    >>> x=torch.rand(2,requires_grad=True,dtype=torch.float64,device=mydevice)
    >>> x_l=torch.ones(2,device=mydevice)*(-1.0)
    >>> x_u=torch.ones(2,device=mydevice)
    >>> optimizer=LBFGSB([x],lower_bound=x_l, upper_bound=x_u, history_size=7, max_iter=4, batch_mode=True)
    >>> def cost_function():
    >>>   f=torch.pow(1.0-x[0],2.0)+100.0*torch.pow(x[1]-x[0]*x[0],2.0)
    >>>   return f
    >>> for ci in range(10):
    >>>   def closure():
    >>>     if torch.is_grad_enabled():
    >>>       optimizer.zero_grad()
    >>>     loss=cost_function()
    >>>     if loss.requires_grad:
    >>>       loss.backward()
    >>>     return loss
    >>>   
    >>>   optimizer.step(closure)
    ------
    """

    def __init__(self, params, lower_bound, upper_bound, max_iter=10,
                 tolerance_grad=1e-5, tolerance_change=1e-20, history_size=7,
                 batch_mode=False, cost_use_gradient=False):
        defaults = dict(max_iter=max_iter,
                        tolerance_grad=tolerance_grad, tolerance_change=tolerance_change,
                        history_size=history_size,
                        batch_mode=batch_mode,
                        cost_use_gradient=cost_use_gradient)
        super(LBFGSB, self).__init__(params, defaults)

        if len(self.param_groups) != 1:
            raise ValueError("LBFGSB doesn't support per-parameter options "
                             "(parameter groups)")

        self._params = self.param_groups[0]['params']
        self._numel_cache = None
        self._device = self._params[0].device
        self._dtype= self._params[0].dtype
        self._l=lower_bound.clone(memory_format=torch.contiguous_format).to(self._device)
        self._u=upper_bound.clone(memory_format=torch.contiguous_format).to(self._device)
        self._m=history_size
        self._n=self._numel()
        # local storage as matrices (instead of curvature pairs)
        self._W=torch.zeros(self._n,self._m*2,dtype=self._dtype).to(self._device)
        self._Y=torch.zeros(self._n,self._m,dtype=self._dtype).to(self._device)
        self._S=torch.zeros(self._n,self._m,dtype=self._dtype).to(self._device)
        self._M=torch.zeros(self._m*2,self._m*2,dtype=self._dtype).to(self._device)

        self._fit_to_constraints()

        self._eps=tolerance_change
        self._realmax=1e20
        self._theta=1

        # batch mode
        self.running_avg=None
        self.running_avg_sq=None
        self.alphabar=1.0

    def _numel(self):
        if self._numel_cache is None:
            self._numel_cache = reduce(lambda total, p: total + p.numel(), self._params, 0)
        return self._numel_cache

    def _gather_flat_grad(self):
        views = []
        for p in self._params:
            if p.grad is None:
                view = p.data.new(p.data.numel()).zero_()
            elif p.grad.data.is_sparse:
                view = p.grad.data.to_dense().contiguous().view(-1)
            else:
                view = p.grad.data.contiguous().view(-1)
            views.append(view)
        return torch.cat(views, 0)

    def _add_grad(self, step_size, update):
        offset = 0
        for p in self._params:
            numel = p.numel()
            # view as to avoid deprecated pointwise semantics
            p.data.add_(update[offset:offset + numel].view_as(p.data), alpha=step_size)
            offset += numel
        assert offset == self._numel()

    #copy the parameter values out, create a list of vectors
    def _copy_params_out(self):
        return [p.detach().flatten().clone(memory_format=torch.contiguous_format) for p in self._params]

    #copy the parameter values back, dividing the list appropriately
    def _copy_params_in(self,new_params):
        with torch.no_grad():
          for p, pdata in zip(self._params, new_params):
            p.copy_(pdata.view_as(p))

    # restrict parameters to constraints 
    def _fit_to_constraints(self):
        params=[]
        for p in self._params:
            # make a vector
            p = p.detach().flatten()
            params.append(p)
        x=torch.cat(params,0)
        for i in range(x.numel()):
          if (x[i]<self._l[i]):
              x[i]=self._l[i]
          elif (x[i]>self._u[i]):
              x[i]=self._u[i]
        offset = 0
        with torch.no_grad():
          for p in self._params:
            numel = p.numel()
            p.copy_(x[offset:offset + numel].view_as(p))
            offset += numel
        assert offset == self._numel()

    def _get_optimality(self,g):
        # get the inf-norm of the projected gradient
        # pp. 17, (6.1)
        # x: nx1 parameters
        # g: nx1 gradient
        # l: nx1 lower bound
        # u: nx1 upper bound
        x=torch.cat(self._copy_params_out(),0)
        projected_g=x-g
        for i in range(x.numel()):
            if projected_g[i]<self._l[i]:
                projected_g[i]=self._l[i]
            elif projected_g[i]>self._u[i]:
                projected_g[i]=self._u[i]
        projected_g=projected_g-x
        return max(abs(projected_g))

    def _get_breakpoints(self,x,g):
        # compute breakpoints for Cauchy point
        # pp 5-6, (4.1), (4.2), pp. 8, CP initialize \mathcal{F}
        # x: nx1 parameters
        # g: nx1 gradient
        # l: nx1 lower bound
        # u: nx1 upper bound
        # out:
        # t: nx1 breakpoint vector
        # d: nx1 search direction vector
        # F: nx1 indices that sort t from low to high
        t=torch.zeros(self._n,1,dtype=self._dtype,device=self._device)
        d=-g
        for i in range(self._n):
            if (g[i]<0.0):
                t[i]=(x[i]-self._u[i])/g[i]
            elif (g[i]>0.0):
                t[i]=(x[i]-self._l[i])/g[i]
            else:
                t[i]=self._realmax

            if (t[i]<self._eps):
                d[i]=0.0

        F=torch.argsort(t.squeeze())

        return t,d.unsqueeze(-1),F

    def _get_cauchy_point(self,g):
        # Generalized Cauchy point
        # pp. 8-9, algorithm CP
        # x: nx1 parameters
        # g: nx1 gradient
        # l: nx1 lower bound
        # u: nx1 upper bound
        # theta: >0, scaling
        # W: nx2m 
        # M: 2mx2m
        # out:
        # xc: nx1 the generalized Cauchy point
        # c: 2mx1 initialization vector for subspace minimization

        x=torch.cat(self._copy_params_out(),0)
        tt,d,F=self._get_breakpoints(x,g)
        xc=x.clone()
        c=torch.zeros(2*self._m,1,dtype=self._dtype,device=self._device)
        p=torch.mm(self._W.transpose(0,1),d)
        fp=-torch.mm(d.transpose(0,1),d)
        fpp=-self._theta*fp-torch.mm(p.transpose(0,1),torch.mm(self._M,p))
        fp=fp.squeeze()
        fpp=fpp.squeeze()
        fpp0=-self._theta*fp
        if (fpp != 0.0):
          dt_min=-fp/fpp
        else:
          dt_min=-fp/self._eps
        t_old=0
        # find lowest index i where F[i] is positive (minimum t)
        for j in range(self._n):
            i=j
            if F[i]>=0.0:
                break
        b=F[i]
        t=tt[b]
        dt=t-t_old

        while (i<self._n) and (dt_min>dt):
            if d[b]>0.0:
                xc[b]=self._u[b]
            elif d[b]<0.0:
                xc[b]=self._l[b]

            zb=xc[b]-x[b]
            c=c+dt*p
            gb=g[b]
            Wbt=self._W[b,:]
            Wbt=Wbt.unsqueeze(-1).transpose(0,1)
            fp=fp+dt*fpp+gb*gb+self._theta*gb*zb-gb*torch.mm(Wbt,torch.mm(self._M,c))
            fpp=fpp-self._theta*gb*gb-2.0*gb*torch.mm(Wbt,torch.mm(self._M,p))-gb*gb*torch.mm(Wbt,torch.mm(self._M,Wbt.transpose(0,1)))
            fp=fp.squeeze()
            fpp=fpp.squeeze()
            fpp=max(self._eps*fpp0,fpp)
            p=p+gb*Wbt.transpose(0,1)
            d[b]=0.0
            if (fpp != 0.0):
              dt_min=-fp/fpp
            else:
              dt_min=-fp/self._eps
            t_old=t
            i=i+1
            if i<self._n:
                b=F[i]
                t=tt[b]
                dt=t-t_old
          
        dt_min=max(dt_min,0.0)
        t_old=t_old+dt_min
        for j in range(i,self._n):
            idx=F[j]
            xc[idx]=x[idx]+t_old*d[idx]

        c = c + dt_min*p

        return xc,c

    def _subspace_min(self,g,xc,c):
        # subspace minimization for the quadratic model over free variables
        # direct primal method, pp 12
        # x: nx1 parameters
        # g: nx1 gradient
        # l: nx1 lower bound
        # u: nx1 upper bound
        # xc: nx1 generalized Cauchy point
        # c: 2mx 1 minimization initialization vector
        # theta: >0, scaling
        # W: nx2m 
        # M: 2mx2m
        # out:
        # xbar: nx1 minimizer 
        # line_search_flag: bool

        line_search_flag=True
        free_vars_index=list()
        for i in range(self._n):
            if (xc[i] != self._u[i]) and (xc[i] != self._l[i]):
                free_vars_index.append(i)

        n_free_vars=len(free_vars_index)
        if n_free_vars==0:
            xbar=xc.clone()
            line_search_flag=False
            return xbar,line_search_flag

        WtZ=torch.zeros((2*self._m,n_free_vars),dtype=self._dtype,device=self._device)
        # each column of WtZ (2*m values) = row of i-th free variable in W (2*m values)
        for i in range(n_free_vars):
            WtZ[:,i]=self._W[free_vars_index[i],:]

        x=torch.cat(self._copy_params_out(),0)
        rr=g+self._theta*(xc-x) - torch.mm(self._W,torch.mm(self._M,c)).squeeze()
        r=torch.zeros(n_free_vars,1,dtype=self._dtype,device=self._device)
        for i in range(n_free_vars):
            r[i]=rr[free_vars_index[i]]

        invtheta=1.0/self._theta
        v=torch.mm(self._M,torch.mm(WtZ,r))
        N=invtheta*torch.mm(WtZ,WtZ.transpose(0,1))
        N=torch.eye(2*self._m).to(self._device)-torch.mm(self._M,N)
        v,_,_,_=torch.linalg.lstsq(N,v,rcond=None)
        du=-invtheta*r-invtheta*invtheta*torch.mm(WtZ.transpose(0,1),v)

        alpha_star=self._find_alpha(xc,du,free_vars_index)
        d_star=alpha_star*du
        xbar=xc.clone()
        for i in range(n_free_vars):
            idx=free_vars_index[i]
            xbar[idx]=xbar[idx]+d_star[i]

        return xbar,line_search_flag

    def _find_alpha(self, xc, du, free_vars_index):
        # pp. 11, (5.8)
        # l: nx1 lower bound
        # u: nx1 upper bound
        # xc: nx1 generalized Cauchy point
        # du: n_free_varsx1
        # free_vars_index:  n_free_varsx1 indices of free variables
        # out:
        # alpha_star: positive scaling parameter

        n_free_vars=len(free_vars_index)
        alpha_star=1.0
        for i in range(n_free_vars):
            idx=free_vars_index[i]
            if du[i]>0.0:
                alpha_star=min(alpha_star,(self._u[idx]-xc[idx])/du[i])
            elif du[i]<0.0:
                alpha_star=min(alpha_star,(self._l[idx]-xc[idx])/du[i])

        return alpha_star


    def _linesearch_backtrack(self, closure, f_old, gk, pk, alphabar):
        """Line search (backtracking)

        Arguments:
            closure (callable): A closure that reevaluates the model
                and returns the loss.
            f_old: original cost
            gk: gradient vector
            pk: step direction vector
            alphabar: max step size
        """
        c1=1e-4
        citer=35
        alphak=alphabar

        x0list=self._copy_params_out()
        xk=[x.clone() for x in x0list]
        self._add_grad(alphak,pk)
        f_new=float(closure())
        s=gk
        prodterm=c1*s.dot(pk)
        ci=0
        while (ci<citer and (math.isnan(f_new) or f_new>f_old+alphak*prodterm)):
            alphak=0.5*alphak
            self._copy_params_in(xk)
            self._add_grad(alphak,pk)
            f_new=float(closure())
            ci=ci+1

        self._copy_params_in(xk)
        return alphak


    def _strong_wolfe(self, closure, f0, g0, p):
        # line search to satisfy strong Wolfe conditions
        # Alg 3.5, pp. 60, Numerical optimization Nocedal & Wright
        # cost: cost function R^n -> 1
        # gradient: gradient function R^n -> R^n
        # x0: nx1 initial parameters
        # f0: 1 intial cost
        # g0: nx1 initial gradient
        # p: nx1 intial search direction
        # out:
        # alpha: step length

        c1=1e-4
        c2=0.9
        alpha_max=2.5
        alpha_im1=0
        alpha_i=1
        f_im1=f0
        dphi0=torch.dot(g0,p)

        # make a copy of original params
        x0list=self._copy_params_out()
        x0=[x.clone() for x in x0list]

        i=0
        max_iters=20
        while 1:
            # x=x0+alpha_i*p
            self._copy_params_in(x0)
            self._add_grad(alpha_i,p)
            f_i=float(closure())
            if (f_i>f0+c1*dphi0) or ((i>1) and (f_i>f_im1)):
                alpha=self._alpha_zoom(closure,x0,f0,g0,p,alpha_im1,alpha_i)
                break
            g_i=self._gather_flat_grad()
            dphi=torch.dot(g_i,p)
            if (abs(dphi)<=-c2*dphi0):
                alpha=alpha_i
                break
            if (dphi>=0.0):
                alpha=self._alpha_zoom(closure,x0,f0,g0,p,alpha_i,alpha_im1)
                break
            alpha_im1=alpha_i
            f_im1=f_i
            alpha_i=alpha_i+0.8*(alpha_max-alpha_i)
            if (i>max_iters):
                alpha=alpha_i
                break
            i=i+1

        # restore original params
        self._copy_params_in(x0)
        return alpha


    def _alpha_zoom(self, closure, x0, f0, g0, p, alpha_lo, alpha_hi):
        # Alg 3.6, pp. 61, Numerical optimization Nocedal & Wright
        # cost: cost function R^n -> 1
        # gradient: gradient function R^n -> R^n
        # x0: list() initial parameters
        # f0: 1 intial cost
        # g0: nx1 initial gradient
        # p: nx1 intial search direction
        # alpha_lo: low limit for alpha
        # alpha_hi: high limit for alpha
        # out:
        # alpha: zoomed step length
        c1=1e-4
        c2=0.9
        i=0
        max_iters=20
        dphi0=torch.dot(g0,p)
        while 1:
            alpha_i=0.5*(alpha_lo+alpha_hi)
            alpha=alpha_i
            # x=x0+alpha_i*p
            self._copy_params_in(x0)
            self._add_grad(alpha_i,p)
            f_i=float(closure())
            g_i=self._gather_flat_grad()
            # x_lo=x0+alpha_lo*p
            self._copy_params_in(x0)
            self._add_grad(alpha_lo,p)
            f_lo=float(closure())
            if ((f_i>f0+c1*alpha_i*dphi0) or (f_i>=f_lo)):
                alpha_hi=alpha_i
            else:
                dphi=torch.dot(g_i,p)
                if ((abs(dphi)<=-c2*dphi0)):
                    alpha=alpha_i
                    break
                if (dphi*(alpha_hi-alpha_lo)>=0.0):
                    alpha_hi=alpha_lo
                alpha_lo=alpha_i
            i=i+1
            if (i>max_iters):
                alpha=alpha_i
                break

        return alpha




    def step(self, closure):
        """Performs a single optimization step.

        Arguments:
            closure (callable): A closure that reevaluates the model
                and returns the loss.
        """
        assert len(self.param_groups) == 1

        group = self.param_groups[0]
        max_iter = group['max_iter']
        tolerance_grad = group['tolerance_grad']
        tolerance_change = group['tolerance_change']
        history_size = group['history_size']

        batch_mode = group['batch_mode']
        cost_use_gradient = group['cost_use_gradient']


        # NOTE: LBFGS has only global state, but we register it as state for
        # the first param, because this helps with casting in load_state_dict
        state = self.state[self._params[0]]
        state.setdefault('func_evals', 0)
        state.setdefault('n_iter', 0)


        # evaluate initial f(x) and df/dx
        orig_loss = closure()
        f= float(orig_loss)
        current_evals = 1
        state['func_evals'] += 1

        g=self._gather_flat_grad()
        abs_grad_sum = g.abs().sum()

        if torch.isnan(abs_grad_sum) or abs_grad_sum <= tolerance_grad:
            return orig_loss

        n_iter=0

        if batch_mode and state['n_iter']==0:
            self.running_avg=torch.zeros_like(g.data)
            self.running_avg_sq=torch.zeros_like(g.data)

        while (self._get_optimality(g)>tolerance_change) and  n_iter<max_iter:
            x_old=torch.cat(self._copy_params_out(),0)
            g_old=g.clone()
            xc,c=self._get_cauchy_point(g)
            xbar,line_search_flag=self._subspace_min(g,xc,c)
            alpha=1.0
            p=xbar-x_old
            if (line_search_flag):
                if not batch_mode:
                  alpha=self._strong_wolfe(closure,f,g,p)
                else:
                  if not cost_use_gradient:
                        torch.set_grad_enabled(False)
                  alpha=self._linesearch_backtrack(closure,f,g,p,self.alphabar)
                  if not cost_use_gradient:
                        torch.set_grad_enabled(True)

            self._add_grad(alpha,p)

            f=float(closure())
            g=self._gather_flat_grad()
            y=g-g_old
            x=torch.cat(self._copy_params_out(),0)
            s=x-x_old
            curv=(torch.dot(s,y))
            n_iter +=1
            state['n_iter'] +=1


            batch_changed=batch_mode and (n_iter==1 and state['n_iter']>1)
            if batch_changed:
                tmp_grad_1=g_old.clone(memory_format=torch.contiguous_format)
                tmp_grad_1.add_(self.running_avg,alpha=-1.0) # grad-oldmean
                self.running_avg.add_(tmp_grad_1,alpha=1.0/state['n_iter'])
                tmp_grad_2=g_old.clone(memory_format=torch.contiguous_format)
                tmp_grad_2.add_(self.running_avg,alpha=-1.0) # grad-newmean
                self.running_avg_sq.addcmul_(tmp_grad_2,tmp_grad_1,value=1) # # +(grad-newmean)(grad-oldmean)
                self.alphabar=1.0/(1.0+self.running_avg_sq.sum()/((state['n_iter']-1)*g_old.norm().item()))


            if (curv<self._eps):
                if be_verbose:
                   print('Warning: negative curvature detected, skipping update')
                n_iter+=1
                continue
            # in batch mode, do not update Y and S if the batch has changed
            if not batch_changed:
                if (n_iter<self._m):
                    self._Y[:,n_iter]=y.squeeze()
                    self._S[:,n_iter]=s.squeeze()
                else:
                    self._Y[:,0:self._m-1]=self._Y[:,1:self._m]
                    self._S[:,0:self._m-1]=self._S[:,1:self._m]
                    self._Y[:,-1]=y.squeeze()
                    self._S[:,-1]=s.squeeze()

                self._theta=torch.dot(y,y)/torch.dot(y,s)
                self._W[:,0:self._m]=self._Y
                self._W[:,self._m:2*self._m]=self._theta*self._S
                A=torch.mm(self._S.transpose(0,1),self._Y)
                L=torch.tril(A,-1)
                D=-1.0*torch.diag(torch.diag(A))
                MM=torch.zeros(2*self._m,2*self._m,dtype=self._dtype,device=self._device)
                MM[0:self._m,0:self._m]=D
                MM[0:self._m,self._m:2*self._m]=L.transpose(0,1)
                MM[self._m:2*self._m,0:self._m]=L
                MM[self._m:2*self._m,self._m:2*self._m]=self._theta*torch.mm(self._S.transpose(0,1),self._S)
                self._M=torch.linalg.pinv(MM) 


        if be_verbose and (n_iter==max_iter):
            print('Reached maximum number of iterations,  stopping')

        if be_verbose and (self._get_optimality(g)<self._eps):
            print('Reached required convergence tolerance, stopping')

        return f























def rule_out_domains_derivatives(
    grad_fns,
    lower,
    upper,
    constraints,
    mins,
    maxes,
    var_to_constraints,
):
    """Prune boxes whose interval gradients violate first-order stationarity.

    A box can be removed when some variable is strictly interior to the global
    domain, every relevant inequality constraint is strictly slack, and the
    interval derivative with respect to that variable excludes zero.
    """

    constraint_dependency_mask = build_constraint_dependency_mask(
        var_to_constraints,
        dim=lower.shape[1],
        device=lower.device,
    )
    return rule_out_domains(
        lower,
        upper,
        constraints=constraints,
        grad_fn=grad_fns,
        mins=mins,
        maxes=maxes,
        constraint_dependency_mask=constraint_dependency_mask,
    )

seed = 0
torch.manual_seed(seed)
torch.cuda.manual_seed_all(seed)
def sympy_grad_lambdas(expr, sym_vars,):
    """Return symbolic partial derivatives and one batched torch callable."""

    grad_exprs = tuple(sp.diff(expr, v) for v in sym_vars)
    grad_eval = sp.lambdify(sym_vars, grad_exprs, modules="torch")

    def grad_fn(*x):
        return stack_symbolic_outputs(grad_eval(*x), x)

    return grad_exprs, grad_fn
def optim(f,constraints,bounds,init_guess = None):
    """Run a local bound-constrained optimization, optionally with penalties.

    This helper is used only for local incumbent search inside selected boxes.
    It wraps the custom ``LBFGSB`` optimizer and applies a simple quadratic
    penalty scheme when deferred inequality constraints are present.
    """
    rho = 1

    b = bounds.packed()

    init_midpoint = torch.mean(b,axis = 1)
    if init_guess is None:
        x = init_midpoint.detach().clone()
    else:
        x = torch.tensor(init_guess)
    x.requires_grad_()
    if constraints is not None:
        lam = torch.ones((2,)).requires_grad_()

        x_l=torch.cat([bounds.lower,torch.zeros((2,))])

        x_u=torch.cat([bounds.upper,1e20*torch.ones((2,))])

        optimizer=LBFGSB([x,lam],lower_bound=x_l, upper_bound=x_u, history_size=100, max_iter=250, batch_mode=True,cost_use_gradient=True)

        for ci in range(150):
            print(ci)
            def closure():
                
                optimizer.zero_grad()

                loss = f(x) + (torch.dot(lam,constraints(x))) + torch.sum(torch.max(torch.zeros(len(constraints(x))),torch.dot(lam,constraints(x))**2))*rho/2

                loss.backward()

                return loss
            
            rho *= 1.08

            optimizer.step(closure)

        return x.detach().clone()
    else:

        x_l=bounds.lower

        x_u=bounds.upper

        optimizer=LBFGSB([x],lower_bound=x_l, upper_bound=x_u, history_size=100, max_iter=250, batch_mode=True,cost_use_gradient=True)

        for ci in range(150):
            print(ci)
            def closure():

                optimizer.zero_grad()

                loss = f(x)

                loss.backward()

                return loss

            optimizer.step(closure)

        return x.detach().clone()

def rule_out_domains_cost(lower:torch.tensor,upper:torch.tensor,GUB: float,interval_cost) -> torch.tensor:
    """Discard boxes whose interval lower bound already exceeds the incumbent."""

    L = create_tensor_tuple(lower,upper)

    costs = interval_cost(L)

    mask = costs.lower <= GUB
    
    return lower[mask],upper[mask]


def create_tensor_tuple(lower,upper):
    """Convert packed box bounds into a tuple of per-variable ``IntervalTensor`` objects."""

    n = lower.shape[1]

    return tuple(IntervalTensor(lower[:,i],upper[:,i]) for i in range(n))

def rule_out_domains_constraints(lower:torch.tensor,upper:torch.tensor,constraints: Callable) -> torch.tensor:
    """Discard boxes whose deferred constraints cannot be satisfied anywhere inside."""
    return rule_out_domains(lower, upper, constraints=constraints)


def stack_symbolic_outputs(values, x):
    """Stack lambdified symbolic outputs into tensors or ``IntervalTensor`` objects."""
    if isinstance(values, tuple):
        outputs = values
    elif isinstance(values, list):
        outputs = tuple(values)
    else:
        outputs = (values,)

    if len(outputs) == 0:
        return None

    first_arg = x[0]
    if isinstance(first_arg, IntervalTensor):
        like = first_arg.lower
        interval_mask = torch.as_tensor(
            [isinstance(value, IntervalTensor) for value in outputs],
            dtype=torch.bool,
            device=like.device,
        )
        lower = torch.empty((len(outputs), *like.shape), dtype=like.dtype, device=like.device)
        upper = torch.empty((len(outputs), *like.shape), dtype=like.dtype, device=like.device)

        if bool(torch.any(interval_mask)):
            interval_values = tuple(value for value in outputs if isinstance(value, IntervalTensor))
            lower[interval_mask] = torch.stack(
                tuple(value.lower for value in interval_values),
                dim=0,
            )
            upper[interval_mask] = torch.stack(
                tuple(value.upper for value in interval_values),
                dim=0,
            )

        scalar_mask = ~interval_mask
        if bool(torch.any(scalar_mask)):
            scalar_values = torch.as_tensor(
                [float(value) for value in outputs if not isinstance(value, IntervalTensor)],
                dtype=like.dtype,
                device=like.device,
            )
            scalar_grid = scalar_values.reshape(-1, *([1] * like.ndim)).expand(-1, *like.shape)
            lower[scalar_mask] = scalar_grid
            upper[scalar_mask] = scalar_grid

        return IntervalTensor(lower, upper)

    like = first_arg if isinstance(first_arg, torch.Tensor) else torch.as_tensor(first_arg)
    normalized = tuple(
        value if isinstance(value, torch.Tensor) else torch.full_like(like, float(value))
        for value in outputs
    )
    return torch.stack(normalized, dim=0)


def _select_interval_columns(
    values: IntervalTensor,
    keep_mask: torch.Tensor,
) -> IntervalTensor:
    """Filter an IntervalTensor whose box axis is the trailing dimension."""
    piecewise_mask = None
    if isinstance(values.piecewise_mask, torch.Tensor):
        piecewise_mask = values.piecewise_mask[..., keep_mask]
    return IntervalTensor(
        values.lower[..., keep_mask],
        values.upper[..., keep_mask],
        piecewise_mask=piecewise_mask,
    )


def build_constraint_dependency_mask(
    constraint_map,
    dim: int,
    num_constraints: int | None = None,
    device=None,
) -> torch.Tensor:
    """Build a dense variable-to-constraint dependency mask once per problem."""
    if dim < 0:
        raise ValueError(f"dim must be non-negative, got {dim}")
    if not constraint_map:
        width = 0 if num_constraints is None else int(num_constraints)
        return torch.zeros((dim, max(width, 0)), dtype=torch.bool, device=device)

    if num_constraints is None:
        num_constraints = (
            max((idx for indices in constraint_map.values() for idx in indices), default=-1)
            + 1
        )

    mask = torch.zeros((dim, max(int(num_constraints), 0)), dtype=torch.bool, device=device)
    row_indices = []
    col_indices = []
    for var_idx, indices in constraint_map.items():
        row_indices.extend([var_idx] * len(indices))
        col_indices.extend(indices)

    if row_indices:
        mask[
            torch.as_tensor(row_indices, dtype=torch.long, device=device),
            torch.as_tensor(col_indices, dtype=torch.long, device=device),
        ] = True

    return mask


def _aligned_constraint_dependency_mask(
    constraint_dependency_mask: torch.Tensor | None,
    dim: int,
    num_constraints: int,
    device,
) -> torch.Tensor:
    aligned_mask = torch.zeros((dim, num_constraints), dtype=torch.bool, device=device)
    if constraint_dependency_mask is None or num_constraints == 0:
        return aligned_mask

    source = constraint_dependency_mask.to(device=device, dtype=torch.bool)
    rows = min(dim, source.shape[0])
    cols = min(num_constraints, source.shape[1])
    aligned_mask[:rows, :cols] = source[:rows, :cols]
    return aligned_mask


def _extract_affine_constraint_data(
    constraint_exprs,
    symbols,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Extract numeric affine inequalities `A x + b <= 0` from symbolic constraints."""
    rows = []
    biases = []
    for expr in constraint_exprs:
        try:
            poly = sp.Poly(sp.expand(expr), *symbols)
        except sp.PolynomialError:
            continue
        if poly.total_degree() > 1:
            continue

        coeff_row = []
        for symbol in symbols:
            coeff = sp.simplify(poly.coeff_monomial(symbol))
            if coeff.free_symbols:
                coeff_row = []
                break
            coeff_row.append(float(sp.N(coeff)))
        if not coeff_row:
            continue

        bias = sp.simplify(poly.coeff_monomial(1))
        if bias.free_symbols:
            continue
        rows.append(coeff_row)
        biases.append(float(sp.N(bias)))

    if not rows:
        return (
            torch.empty((0, len(symbols)), dtype=torch.float64),
            torch.empty((0,), dtype=torch.float64),
        )
    return (
        torch.tensor(rows, dtype=torch.float64),
        torch.tensor(biases, dtype=torch.float64),
    )


def tighten_boxes_via_constraints(
    lower: torch.Tensor,
    upper: torch.Tensor,
    constraints: Callable | None,
    *,
    passes: int = 2,
    return_keep_mask: bool = False,
) -> tuple[torch.Tensor, torch.Tensor] | tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Tighten boxes using certified affine inequality propagation."""
    if (
        constraints is None
        or passes <= 0
        or len(lower) == 0
        or not hasattr(constraints, "affine_a")
        or constraints.affine_a.numel() == 0
    ):
        keep_mask = torch.ones(len(lower), dtype=torch.bool, device=lower.device)
        if return_keep_mask:
            return lower, upper, keep_mask
        return lower, upper

    coeffs = constraints.affine_a.to(device=lower.device, dtype=lower.dtype)
    bias = constraints.affine_b.to(device=lower.device, dtype=lower.dtype)
    tightened_lower = lower.clone()
    tightened_upper = upper.clone()
    keep_mask = torch.ones(len(lower), dtype=torch.bool, device=lower.device)

    for _ in range(int(passes)):
        if not bool(torch.any(keep_mask)):
            break

        active_lower = tightened_lower[keep_mask]
        active_upper = tightened_upper[keep_mask]
        coeff_batch = coeffs.unsqueeze(0)
        selected_points = torch.where(
            coeff_batch >= 0,
            active_lower.unsqueeze(1),
            active_upper.unsqueeze(1),
        )
        min_lhs = (coeff_batch * selected_points).sum(dim=-1) + bias.unsqueeze(0)
        active_keep = torch.all(min_lhs <= 0, dim=1)

        keep_indices = torch.nonzero(keep_mask, as_tuple=False).flatten()
        if not bool(torch.all(active_keep)):
            keep_mask[keep_indices[~active_keep]] = False
        if not bool(torch.any(active_keep)):
            break

        feasible_lower = active_lower[active_keep]
        feasible_upper = active_upper[active_keep]
        feasible_indices = keep_indices[active_keep]

        coeff_batch = coeffs.unsqueeze(0)
        selected_points = torch.where(
            coeff_batch >= 0,
            feasible_lower.unsqueeze(1),
            feasible_upper.unsqueeze(1),
        )
        total_min = (coeff_batch * selected_points).sum(dim=-1, keepdim=True)
        rest_min = total_min - coeff_batch * selected_points

        denom = coeff_batch
        safe_denom = torch.where(
            denom == 0,
            torch.ones_like(denom),
            denom,
        )
        rhs = (-bias.view(1, -1, 1) - rest_min) / safe_denom

        pos_mask = coeff_batch > 0
        neg_mask = coeff_batch < 0
        upper_candidates = torch.where(
            pos_mask,
            rhs,
            torch.full_like(rhs, torch.inf),
        ).amin(dim=1)
        lower_candidates = torch.where(
            neg_mask,
            rhs,
            torch.full_like(rhs, -torch.inf),
        ).amax(dim=1)

        tightened_lower[feasible_indices] = torch.maximum(
            tightened_lower[feasible_indices],
            lower_candidates,
        )
        tightened_upper[feasible_indices] = torch.minimum(
            tightened_upper[feasible_indices],
            upper_candidates,
        )

        feasible_boxes = torch.all(
            tightened_lower[feasible_indices] <= tightened_upper[feasible_indices],
            dim=1,
        )
        if not bool(torch.all(feasible_boxes)):
            keep_mask[feasible_indices[~feasible_boxes]] = False

    kept_lower = tightened_lower[keep_mask]
    kept_upper = tightened_upper[keep_mask]
    if return_keep_mask:
        return kept_lower, kept_upper, keep_mask
    return kept_lower, kept_upper


def rule_out_domains(
    lower: torch.Tensor,
    upper: torch.Tensor,
    *,
    constraints: Callable | None = None,
    grad_fn: Callable | None = None,
    mins: torch.Tensor | None = None,
    maxes: torch.Tensor | None = None,
    constraint_dependency_mask: torch.Tensor | None = None,
    return_keep_mask: bool = False,
) -> tuple[torch.Tensor, torch.Tensor] | tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Prune boxes with one shared interval-object construction."""
    if len(lower) == 0:
        if return_keep_mask:
            keep = torch.empty((0,), dtype=torch.bool, device=lower.device)
            return lower, upper, keep
        return lower, upper

    num_boxes, dim = lower.shape
    device = lower.device
    keep = torch.ones(num_boxes, dtype=torch.bool, device=device)

    box_tuple = create_tensor_tuple(lower, upper)

    consts = constraints(box_tuple) if constraints is not None else None
    if consts is not None and not isinstance(consts, IntervalTensor):
        consts = stack_symbolic_outputs(consts, box_tuple)
    if consts is not None:
        keep &= torch.all(consts.lower <= 0, dim=0)

    if grad_fn is not None and mins is not None and maxes is not None and bool(torch.any(keep)):
        grad_lower = lower[keep]
        grad_upper = upper[keep]
        grad_box_tuple = create_tensor_tuple(grad_lower, grad_upper)
        grads = grad_fn(*grad_box_tuple)
        deriv_nonzero = ((grads.lower > 0) | (grads.upper < 0)).transpose(0, 1)
        interior = (grad_lower > mins.unsqueeze(0)) & (grad_upper < maxes.unsqueeze(0))

        if consts is None:
            slack_by_var = torch.ones(
                (len(grad_lower), dim), dtype=torch.bool, device=device
            )
        else:
            active_consts = _select_interval_columns(consts, keep)
            dependency_mask = _aligned_constraint_dependency_mask(
                constraint_dependency_mask,
                dim,
                active_consts.upper.shape[0],
                device,
            )
            const_slack = (active_consts.upper < 0).transpose(0, 1).unsqueeze(1)
            slack_by_var = torch.all(
                const_slack | ~dependency_mask.unsqueeze(0),
                dim=2,
            )

        keep_indices = torch.nonzero(keep, as_tuple=False).flatten()
        keep[keep_indices] = ~torch.any(
            slack_by_var & interior & deriv_nonzero,
            dim=1,
        )

    kept_lower = lower[keep]
    kept_upper = upper[keep]
    if return_keep_mask:
        return kept_lower, kept_upper, keep
    return kept_lower, kept_upper


def build_domain_pruner(
    *,
    grad_fn: Callable | None,
    constraints: Callable | None,
    mins: torch.Tensor | None,
    maxes: torch.Tensor | None,
    constraint_dependency_mask: torch.Tensor | None,
    return_keep_mask: bool = False,
) -> Callable[[torch.Tensor, torch.Tensor], tuple[torch.Tensor, torch.Tensor]]:
    """Create one reusable box-pruning callable for the optimization loop."""
    return partial(
        rule_out_domains,
        constraints=constraints,
        grad_fn=grad_fn,
        mins=mins,
        maxes=maxes,
        constraint_dependency_mask=constraint_dependency_mask,
        return_keep_mask=return_keep_mask,
    )

def convergence_width(A, B, epsilon):
    """Check convergence via the global active-set width of each variable."""
    if len(A) == 0:
        return True
    min_per_var = torch.min(A, dim=0).values
    max_per_var = torch.max(B, dim=0).values
    widths = torch.abs(max_per_var - min_per_var)
    print(widths)
    return bool(torch.all(widths <= epsilon))


def convergence_diameter(A, B, epsilon):
    """Backward-compatible alias for width-based convergence."""
    return convergence_width(A, B, epsilon)

def convergence_eps(GUB,M,epsilon):
    """Check convergence by comparing incumbent and best lower bound."""

    if torch.abs(GUB-M)/torch.abs(GUB) < epsilon:

        return True
    
    return False

def split_boxes_multidim(
    lower_bounds,
    upper_bounds,
    n: int,
    split_points: int = 1,
    return_parent_index: bool = False,
):
    """
    Vectorized split of many boxes along up to `n` widest dimensions per box.

    Parameters
    ----------
    lower_bounds : array-like or torch.Tensor
        Shape (num_boxes, dim) or (dim,)
    upper_bounds : array-like or torch.Tensor
        Shape (num_boxes, dim) or (dim,)
    n : int
        Number of dimensions to split per box.
    split_points : int
        Number of uniform interior split points per selected dimension.
        `split_points=1` reproduces midpoint splitting.
    return_parent_index : bool
        When ``True``, also return a vector mapping each flattened child box
        back to its parent row in the input batch.

    Returns
    -------
    sub_lower : torch.Tensor
        Stacked lower bounds with shape
        (num_boxes * (split_points+1)^k, dim), where k=min(n, dim).
    sub_upper : torch.Tensor
        Stacked upper bounds with shape
        (num_boxes * (split_points+1)^k, dim), where k=min(n, dim).
    """
    lower = torch.atleast_2d(torch.as_tensor(lower_bounds, dtype=torch.float64))
    upper = torch.atleast_2d(
        torch.as_tensor(upper_bounds, dtype=torch.float64, device=lower.device)
    )

    num_boxes, dim = lower.shape
    k = min(max(int(n), 0), dim)

    segments = max(int(split_points), 1) + 1
    num_children = segments ** k

    widths = upper - lower
    split_dims = torch.topk(widths, k=k, dim=1).indices
    split_l = lower.gather(1, split_dims)
    split_u = upper.gather(1, split_dims)

    sub_lower = lower[:, None, :].expand(num_boxes, num_children, dim).clone()
    sub_upper = upper[:, None, :].expand(num_boxes, num_children, dim).clone()

    child_ids = torch.arange(num_children, device=lower.device)
    powers = (segments ** torch.arange(k, device=lower.device))
    child_idx = ((child_ids[:, None] // powers[None, :]) % segments).long()

    fractions = torch.linspace(
        0.0, 1.0, steps=segments + 1, device=lower.device, dtype=lower.dtype
    )
    edges = split_l[:, :, None] + (split_u - split_l)[:, :, None] * fractions[None, None, :]

    rows = torch.arange(num_boxes, device=lower.device)[:, None, None].expand(num_boxes, num_children, k)
    childs = torch.arange(num_children, device=lower.device)[None, :, None].expand(num_boxes, num_children, k)
    cols = split_dims[:, None, :].expand(num_boxes, num_children, k)
    child_idx_bc = child_idx[None, :, :].expand(num_boxes, num_children, k)

    edges_bc = edges[:, None, :, :].expand(num_boxes, num_children, k, segments + 1)
    split_child_l = torch.gather(edges_bc, 3, child_idx_bc.unsqueeze(-1)).squeeze(-1)
    split_child_u = torch.gather(edges_bc, 3, (child_idx_bc + 1).unsqueeze(-1)).squeeze(-1)

    sub_lower[rows, childs, cols] = split_child_l
    sub_upper[rows, childs, cols] = split_child_u

    sub_lower = sub_lower.reshape(num_boxes * num_children, dim)
    sub_upper = sub_upper.reshape(num_boxes * num_children, dim)
    if not return_parent_index:
        return sub_lower, sub_upper

    parent_index = torch.arange(num_boxes, device=lower.device).repeat_interleave(
        num_children
    )
    return sub_lower, sub_upper, parent_index

def stack_constraint_values(constraints: Callable | None, x: torch.Tensor) -> torch.Tensor | None:
    """Evaluate a constraint callable and stack the scalar outputs.

    Parameters
    ----------
    constraints
        Callable returning an iterable of scalar tensor values, or ``None``.
    x
        Point matrix in the same layout expected by the constraint callable.
    """

    if constraints is None:
        if x.ndim <= 1:
            return torch.empty((0,), dtype=x.dtype, device=x.device)
        return torch.empty((0, *x.shape[1:]), dtype=x.dtype, device=x.device)

    values = constraints(x)
    if values is None:
        if x.ndim <= 1:
            return torch.empty((0,), dtype=x.dtype, device=x.device)
        return torch.empty((0, *x.shape[1:]), dtype=x.dtype, device=x.device)
    if isinstance(values, torch.Tensor):
        return values
    if isinstance(values, (list, tuple)):
        if len(values) == 0:
            if x.ndim <= 1:
                return torch.empty((0,), dtype=x.dtype, device=x.device)
            return torch.empty((0, *x.shape[1:]), dtype=x.dtype, device=x.device)
        like = x if x.ndim <= 1 else x[0]
        normalized = tuple(
            value if isinstance(value, torch.Tensor) else torch.full_like(like, float(value))
            for value in values
        )
        return torch.stack(normalized, dim=0)
    like = x if x.ndim <= 1 else x[0]
    return torch.full_like(like, float(values)).unsqueeze(0)


def point_is_feasible(
    x: torch.Tensor,
    constraints: Callable | None,
    max_constraint_violation: float = 0.0,
) -> bool:
    """Return ``True`` when every constraint is satisfied within tolerance."""
    values = stack_constraint_values(constraints, x)

    tol = torch.as_tensor(
        max_constraint_violation, dtype=values.dtype, device=values.device
    )
    return bool(torch.all(values <= tol))


def feasibility_via_points(
    lower: torch.Tensor | IntervalTensor,
    upper: torch.Tensor | None,
    constraints: Callable | None,
    interval_cost: Callable,
    npoints: int = 3000000,
    max_constraint_violation: float = 0.0,
    point_chunk_size: int | None = None,
):
    """Sample candidate points in boxes and return the best feasible incumbent found."""
    if isinstance(lower, IntervalTensor):
        var_bounds = lower
        lower = var_bounds.lower
        upper = var_bounds.upper
    elif upper is None:
        raise ValueError("upper must be provided when lower is not an IntervalTensor")

    num_domains, dim = lower.shape
    total_points = int(npoints)
    if total_points < 1:
        raise ValueError(f"npoints must be >= 1, got {npoints}")

    chunk_size = total_points if point_chunk_size is None else int(point_chunk_size)
    if chunk_size < 1:
        raise ValueError(
            f"point_chunk_size must be >= 1 when provided, got {point_chunk_size}"
        )

    widths = upper - lower
    samples_per_domain = total_points
    total_samples = num_domains * samples_per_domain
    best_point = None
    best_value = None

    for start in range(0, total_samples, chunk_size):
        current_chunk = min(chunk_size, total_samples - start)
        flat_indices = torch.arange(
            start,
            start + current_chunk,
            device=lower.device,
        )
        domain_idx = torch.div(
            flat_indices,
            samples_per_domain,
            rounding_mode="floor",
        )
        points = torch.rand(
            (current_chunk, dim),
            dtype=lower.dtype,
            device=lower.device,
        )
        points_flat = lower[domain_idx] + points * widths[domain_idx]

        costs = interval_cost(points_flat.T)
        values = stack_constraint_values(constraints, points_flat.T)

        tol = torch.as_tensor(
            max_constraint_violation, dtype=values.dtype, device=values.device
        )
        feasible_mask = torch.all(values <= tol, dim=0)
        if not bool(torch.any(feasible_mask)):
            continue

        feasible_costs = costs[feasible_mask]
        feasible_points = points_flat[feasible_mask]
        chunk_best_idx = feasible_costs.argmin(dim=0)
        chunk_best_value = feasible_costs[chunk_best_idx]
        if best_value is None or bool(chunk_best_value < best_value):
            best_value = chunk_best_value
            best_point = feasible_points[chunk_best_idx]

    if best_point is None:
        return -1
    return best_point

def evaluate_affine_lower_bounds(
    cut_a: torch.Tensor,
    cut_b: torch.Tensor,
    lower: torch.Tensor,
    upper: torch.Tensor,
    cut_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Evaluate affine lower cuts over a batch of boxes."""
    if len(lower) == 0:
        if cut_a.ndim == 3:
            return torch.empty((0,), dtype=lower.dtype, device=lower.device)
        return torch.empty((0,), dtype=lower.dtype, device=lower.device)

    if cut_a.ndim == 2:
        return McCormickTensor._affine_min_over_box(cut_a, cut_b, lower, upper)

    if cut_a.ndim != 3:
        raise ValueError(
            f"cut_a must have rank 2 or 3, got shape {tuple(cut_a.shape)}"
        )

    if lower.ndim == 2:
        lower = lower.unsqueeze(1)
        upper = upper.unsqueeze(1)
    candidate_bounds = McCormickTensor._affine_min_over_box(cut_a, cut_b, lower, upper)
    if cut_mask is None:
        return candidate_bounds.max(dim=1).values

    neg_inf = torch.full_like(candidate_bounds, -torch.inf)
    masked_bounds = torch.where(cut_mask, candidate_bounds, neg_inf)
    return masked_bounds.max(dim=1).values


def evaluate_affine_cut_candidates(
    cut_a: torch.Tensor,
    cut_b: torch.Tensor,
    lower: torch.Tensor,
    upper: torch.Tensor,
) -> torch.Tensor:
    """Evaluate each affine cut over its aligned box batch."""
    if len(lower) == 0:
        if cut_a.ndim == 3:
            return torch.empty(
                (0, cut_a.shape[1]), dtype=lower.dtype, device=lower.device
            )
        return torch.empty((0,), dtype=lower.dtype, device=lower.device)

    if cut_a.ndim == 2:
        return McCormickTensor._affine_min_over_box(cut_a, cut_b, lower, upper)
    if cut_a.ndim != 3:
        raise ValueError(
            f"cut_a must have rank 2 or 3, got shape {tuple(cut_a.shape)}"
        )
    if lower.ndim == 2:
        lower = lower.unsqueeze(1)
        upper = upper.unsqueeze(1)
    return McCormickTensor._affine_min_over_box(cut_a, cut_b, lower, upper)


def bound_tolerance(reference: torch.Tensor) -> float:
    """Return a conservative dtype-scaled tolerance for bound invariants."""
    return 100.0 * torch.finfo(reference.dtype).eps


def _sanitize_mc_cut_candidates(
    cut_a: torch.Tensor,
    cut_b: torch.Tensor,
    cut_lb: torch.Tensor,
    fallback_lb: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Replace non-finite McCormick affine cuts with constant certified cuts."""
    invalid_cut = ~torch.isfinite(cut_lb)
    invalid_cut = invalid_cut | torch.any(~torch.isfinite(cut_a), dim=-1)
    invalid_cut = invalid_cut | ~torch.isfinite(cut_b)
    if not bool(torch.any(invalid_cut)):
        return cut_a, cut_b, cut_lb

    zero_a = torch.zeros_like(cut_a)
    fallback_b = fallback_lb
    safe_cut_a = torch.where(invalid_cut.unsqueeze(-1), zero_a, cut_a)
    safe_cut_b = torch.where(invalid_cut, fallback_b, cut_b)
    safe_cut_lb = torch.where(invalid_cut, fallback_lb, cut_lb)
    return safe_cut_a, safe_cut_b, safe_cut_lb


def _normalize_cut_bundle(
    cut_a: torch.Tensor | None,
    cut_b: torch.Tensor | None,
    cut_mask: torch.Tensor | None,
    *,
    batch_size: int,
    dim: int,
    dtype,
    device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Normalize optional affine state into a `(N, K, d)` bundle layout."""
    if cut_a is None or cut_b is None:
        return (
            torch.empty((batch_size, 0, dim), dtype=dtype, device=device),
            torch.empty((batch_size, 0), dtype=dtype, device=device),
            torch.empty((batch_size, 0), dtype=torch.bool, device=device),
        )

    if cut_a.ndim == 2:
        cut_a = cut_a.unsqueeze(1)
    if cut_b.ndim == 1:
        cut_b = cut_b.unsqueeze(1)
    if cut_a.ndim != 3 or cut_b.ndim != 2:
        raise ValueError(
            "Affine bundle state must have shapes `(N, K, d)` / `(N, K)` or "
            f"`(N, d)` / `(N,)`, got {tuple(cut_a.shape)} and {tuple(cut_b.shape)}."
        )
    if cut_a.shape[0] != batch_size or cut_b.shape[0] != batch_size:
        raise ValueError(
            "Affine bundle state must align with the box batch size. Got "
            f"{cut_a.shape[0]} and {cut_b.shape[0]} for batch size {batch_size}."
        )
    if cut_a.shape[-1] != dim:
        raise ValueError(
            f"Affine bundle dimension mismatch: expected {dim}, got {cut_a.shape[-1]}."
        )

    normalized_a = cut_a.to(device=device, dtype=dtype)
    normalized_b = cut_b.to(device=device, dtype=dtype)
    if cut_mask is None:
        normalized_mask = torch.ones_like(normalized_b, dtype=torch.bool, device=device)
    else:
        if cut_mask.ndim == 1:
            cut_mask = cut_mask.unsqueeze(1)
        normalized_mask = cut_mask.to(device=device, dtype=torch.bool)
        if normalized_mask.shape != normalized_b.shape:
            raise ValueError(
                "cut_mask must match cut_b after normalization. Got "
                f"{tuple(normalized_mask.shape)} and {tuple(normalized_b.shape)}."
            )
    return normalized_a, normalized_b, normalized_mask


def _constant_cut_bundle(
    bounds: torch.Tensor,
    dim: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Create one constant affine cut per box."""
    if bounds.ndim == 1:
        bounds = bounds.unsqueeze(1)
    zero_a = torch.zeros(
        (*bounds.shape, dim),
        dtype=bounds.dtype,
        device=bounds.device,
    )
    cut_mask = torch.ones_like(bounds, dtype=torch.bool, device=bounds.device)
    return zero_a, bounds, cut_mask


def _gather_cut_bundle(
    cut_a: torch.Tensor,
    cut_b: torch.Tensor,
    cut_mask: torch.Tensor,
    indices: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Gather bundle members along the cut axis."""
    gather_idx = indices.unsqueeze(-1).expand(-1, -1, cut_a.shape[-1])
    return (
        torch.gather(cut_a, 1, gather_idx),
        torch.gather(cut_b, 1, indices),
        torch.gather(cut_mask, 1, indices),
    )


def _build_mc_anchor_policy(
    lower: torch.Tensor,
    upper: torch.Tensor,
    *,
    num_cut_points: int,
) -> torch.Tensor:
    """Build a deterministic mixed anchor set for McCormick bundles."""
    if len(lower) == 0:
        return torch.empty((0, 0, lower.shape[1]), dtype=lower.dtype, device=lower.device)

    midpoint = (lower + upper) / 2
    widths = upper - lower
    anchors = [midpoint.unsqueeze(1)]

    diag_points = max(int(num_cut_points), 2)
    alphas = torch.linspace(
        0.0,
        1.0,
        steps=diag_points,
        dtype=lower.dtype,
        device=lower.device,
    )
    diagonal = lower[:, None, :] + alphas[None, :, None] * widths[:, None, :]
    anchors.append(diagonal)

    num_face_dims = min(3, lower.shape[1])
    if num_face_dims > 0:
        widest_dims = widths.topk(k=num_face_dims, dim=1).indices
        fractions = torch.tensor(
            [0.25, 0.5, 0.75],
            dtype=lower.dtype,
            device=lower.device,
        )
        for rank in range(num_face_dims):
            dim_idx = widest_dims[:, rank]
            dim_lower = lower.gather(1, dim_idx.unsqueeze(1))
            dim_width = widths.gather(1, dim_idx.unsqueeze(1))
            for frac in fractions:
                anchor = midpoint.clone()
                anchor.scatter_(
                    1,
                    dim_idx.unsqueeze(1),
                    dim_lower + frac * dim_width,
                )
                anchors.append(anchor.unsqueeze(1))

    return torch.cat(anchors, dim=1)


def _extract_hybrid_lower_bound_terms(
    sp_function,
    sp_symbols,
) -> list[tuple[str, float, int | None, int | None]] | None:
    """Extract a narrow Gibbs-oriented additive structure when available."""
    if sp_function is None or sp_symbols is None:
        return None

    symbol_to_index = {symbol: idx for idx, symbol in enumerate(sp_symbols)}
    terms = []
    expanded = sp.expand(sp_function)
    for raw_term in sp.Add.make_args(expanded):
        coeff, factors = raw_term.as_coeff_mul()
        coeff = sp.simplify(coeff)
        if coeff.free_symbols:
            return None
        coeff_value = float(sp.N(coeff))

        symbol_factors = []
        log_symbol = None
        unsupported = False
        for factor in factors:
            simplified = sp.simplify(factor)
            if simplified == 1:
                continue
            if simplified in symbol_to_index:
                symbol_factors.append(symbol_to_index[simplified])
                continue
            if (
                simplified.func == sp.log
                and len(simplified.args) == 1
                and simplified.args[0] in symbol_to_index
            ):
                log_index = symbol_to_index[simplified.args[0]]
                if log_symbol is not None:
                    unsupported = True
                    break
                log_symbol = log_index
                continue
            unsupported = True
            break

        if unsupported:
            return None
        if not symbol_factors and log_symbol is None:
            terms.append(("constant", coeff_value, None, None))
            continue
        if len(symbol_factors) == 1 and log_symbol is None:
            terms.append(("linear", coeff_value, symbol_factors[0], None))
            continue
        if len(symbol_factors) == 2 and log_symbol is None:
            i, j = symbol_factors
            if i == j:
                return None
            if i > j:
                i, j = j, i
            terms.append(("bilinear", coeff_value, i, j))
            continue
        if len(symbol_factors) == 1 and log_symbol == symbol_factors[0]:
            if coeff_value <= 0:
                return None
            terms.append(("entropy", coeff_value, symbol_factors[0], None))
            continue
        return None

    return terms


def objective_supports_certified_mccormick(
    sp_function,
    _sp_symbols=None,
) -> bool:
    """Return whether the symbolic objective stays inside the certified McCormick subset.

    The current fail-closed policy is intentionally narrow: unresolved symbolic
    ``Piecewise`` is treated as unsafe for optimizer-facing certified McCormick
    bounds and falls back to interval bounds instead.
    """
    if sp_function is None or _sp_symbols is None:
        return True
    return len(sp_function.atoms(sp.Piecewise)) == 0


def _build_hybrid_lower_bound_bundle(
    lower: torch.Tensor,
    upper: torch.Tensor,
    anchors: torch.Tensor,
    hybrid_terms: list[tuple[str, float, int | None, int | None]] | None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None:
    """Build Gibbs-aware affine cuts when the symbolic structure is supported."""
    if hybrid_terms is None or len(lower) == 0:
        return None

    num_boxes, num_anchors, dim = anchors.shape
    cut_a = torch.zeros(
        (num_boxes, num_anchors, dim),
        dtype=lower.dtype,
        device=lower.device,
    )
    cut_b = torch.zeros(
        (num_boxes, num_anchors),
        dtype=lower.dtype,
        device=lower.device,
    )
    tiny = torch.finfo(lower.dtype).tiny

    for kind, coeff, i, j in hybrid_terms:
        coeff_t = torch.as_tensor(coeff, dtype=lower.dtype, device=lower.device)
        if kind == "constant":
            cut_b = cut_b + coeff_t
            continue
        if kind == "linear":
            cut_a[:, :, i] = cut_a[:, :, i] + coeff_t
            continue
        if kind == "entropy":
            x0 = anchors[:, :, i].clamp_min(tiny)
            slope = coeff_t * (torch.log(x0) + 1.0)
            intercept = coeff_t * x0 * torch.log(x0) - slope * x0
            cut_a[:, :, i] = cut_a[:, :, i] + slope
            cut_b = cut_b + intercept
            continue
        if kind != "bilinear":
            return None

        x_lo = lower[:, i]
        x_hi = upper[:, i]
        y_lo = lower[:, j]
        y_hi = upper[:, j]

        plane1_a = torch.zeros((num_boxes, dim), dtype=lower.dtype, device=lower.device)
        plane2_a = torch.zeros((num_boxes, dim), dtype=lower.dtype, device=lower.device)
        if coeff >= 0:
            plane1_a[:, i] = coeff_t * y_lo
            plane1_a[:, j] = coeff_t * x_lo
            plane1_b = -coeff_t * x_lo * y_lo
            plane2_a[:, i] = coeff_t * y_hi
            plane2_a[:, j] = coeff_t * x_hi
            plane2_b = -coeff_t * x_hi * y_hi
        else:
            plane1_a[:, i] = coeff_t * y_lo
            plane1_a[:, j] = coeff_t * x_hi
            plane1_b = -coeff_t * x_hi * y_lo
            plane2_a[:, i] = coeff_t * y_hi
            plane2_a[:, j] = coeff_t * x_lo
            plane2_b = -coeff_t * x_lo * y_hi

        plane1_lb = evaluate_affine_lower_bounds(plane1_a, plane1_b, lower, upper)
        plane2_lb = evaluate_affine_lower_bounds(plane2_a, plane2_b, lower, upper)
        use_plane2 = plane2_lb > plane1_lb
        term_a = torch.where(use_plane2.unsqueeze(-1), plane2_a, plane1_a)
        term_b = torch.where(use_plane2, plane2_b, plane1_b)

        cut_a = cut_a + term_a.unsqueeze(1)
        cut_b = cut_b + term_b.unsqueeze(1)

    cut_mask = torch.ones_like(cut_b, dtype=torch.bool, device=cut_b.device)
    return cut_a, cut_b, cut_mask


def _prune_cut_bundle(
    lower: torch.Tensor,
    upper: torch.Tensor,
    cut_a: torch.Tensor,
    cut_b: torch.Tensor,
    cut_mask: torch.Tensor,
    *,
    mc_bundle_size: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Keep the best certified affine cuts for each box."""
    if cut_a.shape[1] == 0:
        raise ValueError("Cannot prune an empty McCormick cut bundle.")

    candidate_lb = evaluate_affine_cut_candidates(cut_a, cut_b, lower, upper)
    valid_mask = cut_mask & torch.isfinite(candidate_lb)
    valid_mask = valid_mask & torch.isfinite(cut_b)
    valid_mask = valid_mask & torch.all(torch.isfinite(cut_a), dim=-1)

    masked_lb = torch.where(
        valid_mask,
        candidate_lb,
        torch.full_like(candidate_lb, -torch.inf),
    )
    keep_k = min(max(int(mc_bundle_size), 1), cut_a.shape[1])
    top_values, top_indices = torch.topk(masked_lb, k=keep_k, dim=1)
    best_a, best_b, best_mask = _gather_cut_bundle(cut_a, cut_b, valid_mask, top_indices)
    bounds = torch.where(
        best_mask,
        top_values,
        torch.full_like(top_values, -torch.inf),
    ).max(dim=1).values
    return bounds, best_a, best_b, best_mask


def validate_child_subset(
    child_lower: torch.Tensor,
    child_upper: torch.Tensor,
    parent_lower: torch.Tensor,
    parent_upper: torch.Tensor,
    tol: float,
):
    """Ensure each child box is contained in the parent box used for cut reuse."""
    if len(child_lower) == 0:
        return

    violations = torch.any(
        (child_lower < (parent_lower - tol)) | (child_upper > (parent_upper + tol)),
        dim=1,
    )
    if bool(torch.any(violations)):
        raise RuntimeError(
            "Attempted to reuse a McCormick affine cut on a box that is not a subset "
            "of the certified parent box."
        )


def validate_cut_state(
    lower: torch.Tensor,
    upper: torch.Tensor,
    bounds: torch.Tensor,
    cut_a: torch.Tensor,
    cut_b: torch.Tensor,
    cut_mask: torch.Tensor,
    tol: float,
):
    """Check that each stored affine cut certifies its aligned active-box bound."""
    if len(lower) == 0:
        return

    certified_bounds = evaluate_affine_lower_bounds(
        cut_a,
        cut_b,
        lower,
        upper,
        cut_mask=cut_mask,
    )
    if not torch.allclose(bounds, certified_bounds, atol=tol, rtol=0.0):
        max_diff = torch.max(torch.abs(bounds - certified_bounds)).item()
        raise RuntimeError(
            "Stored McCormick affine cuts do not certify the aligned active-box "
            f"lower bounds (max diff {max_diff})."
        )


def compute_mc_lower_bounds_single_cut(
    lower: torch.Tensor,
    upper: torch.Tensor,
    interval_cost: Callable,
    num_cut_points: int = 3,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Legacy single-cut McCormick lower bound path retained for comparisons."""
    if len(lower) == 0:
        dim = lower.shape[1] if lower.ndim > 1 else 0
        return (
            torch.empty((0,), dtype=lower.dtype, device=lower.device),
            torch.empty((0, dim), dtype=lower.dtype, device=lower.device),
            torch.empty((0,), dtype=lower.dtype, device=lower.device),
        )

    if int(num_cut_points) < 1:
        raise ValueError(f"num_cut_points must be >= 1, got {num_cut_points}")

    if int(num_cut_points) == 1:
        anchors = ((lower + upper) / 2).unsqueeze(1)
    else:
        alphas = torch.linspace(
            0.0, 1.0, steps=int(num_cut_points), dtype=lower.dtype, device=lower.device
        )
        anchors = lower[:, None, :] + alphas[None, :, None] * (upper - lower)[:, None, :]

    expanded_lower = lower[:, None, :].expand_as(anchors)
    expanded_upper = upper[:, None, :].expand_as(anchors)
    mc_tuple = create_mc_tuple(expanded_lower, expanded_upper, anchors)
    mc_value = interval_cost(mc_tuple)
    (cut_a, cut_b), _ = mc_value.cut_coeffs(anchors)
    cut_lb = evaluate_affine_cut_candidates(cut_a, cut_b, expanded_lower, expanded_upper)
    fallback_lb = mc_value.lower
    cut_a, cut_b, cut_lb = _sanitize_mc_cut_candidates(
        cut_a,
        cut_b,
        cut_lb,
        fallback_lb,
    )

    best_idx = cut_lb.argmax(dim=1)
    row_idx = torch.arange(len(lower), device=lower.device)
    best_lb = cut_lb[row_idx, best_idx]
    best_cut_a = cut_a[row_idx, best_idx]
    best_cut_b = cut_b[row_idx, best_idx]
    return best_lb, best_cut_a, best_cut_b


def compute_mc_lower_bounds_with_cut_state(
    lower: torch.Tensor,
    upper: torch.Tensor,
    interval_cost: Callable,
    num_cut_points: int = 3,
    mc_bundle_size: int = 8,
    inherited_cut_a: torch.Tensor | None = None,
    inherited_cut_b: torch.Tensor | None = None,
    inherited_cut_mask: torch.Tensor | None = None,
    use_inherited_cut_bundles: bool = True,
    hybrid_terms: list[tuple[str, float, int | None, int | None]] | None = None,
    sp_function=None,
    sp_symbols=None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return certified McCormick lower bounds together with the retained affine bundle."""
    if len(lower) == 0:
        dim = lower.shape[1] if lower.ndim > 1 else 0
        return (
            torch.empty((0,), dtype=lower.dtype, device=lower.device),
            torch.empty((0, 0, dim), dtype=lower.dtype, device=lower.device),
            torch.empty((0, 0), dtype=lower.dtype, device=lower.device),
            torch.empty((0, 0), dtype=torch.bool, device=lower.device),
        )

    if int(mc_bundle_size) < 1:
        raise ValueError(f"mc_bundle_size must be >= 1, got {mc_bundle_size}")
    if not objective_supports_certified_mccormick(sp_function, sp_symbols):
        interval_bounds = compute_interval_lower_bounds(lower, upper, interval_cost)
        dim = lower.shape[1]
        cut_a, cut_b, cut_mask = _constant_cut_bundle(interval_bounds, dim)
        return interval_bounds, cut_a, cut_b, cut_mask
    if hybrid_terms is None:
        hybrid_terms = _extract_hybrid_lower_bound_terms(sp_function, sp_symbols)
    dim = lower.shape[1]
    base_anchor = ((lower + upper) / 2).unsqueeze(1)
    mc_tuple = create_mc_tuple(
        lower[:, None, :],
        upper[:, None, :],
        base_anchor,
    )
    mc_value = interval_cost(mc_tuple)
    fallback_lb = mc_value.lower
    const_cut_a, const_cut_b, const_cut_mask = _constant_cut_bundle(fallback_lb, dim)
    candidate_a = const_cut_a
    candidate_b = const_cut_b
    candidate_mask = const_cut_mask

    if hybrid_terms is not None:
        anchors = _build_mc_anchor_policy(lower, upper, num_cut_points=num_cut_points)
        hybrid_bundle = _build_hybrid_lower_bound_bundle(
            lower,
            upper,
            anchors,
            hybrid_terms,
        )
        if hybrid_bundle is not None:
            hybrid_a, hybrid_b, hybrid_mask = hybrid_bundle
            candidate_a = torch.cat((candidate_a, hybrid_a), dim=1)
            candidate_b = torch.cat((candidate_b, hybrid_b), dim=1)
            candidate_mask = torch.cat((candidate_mask, hybrid_mask), dim=1)

    if use_inherited_cut_bundles:
        inherited_a, inherited_b, inherited_mask = _normalize_cut_bundle(
            inherited_cut_a,
            inherited_cut_b,
            inherited_cut_mask,
            batch_size=len(lower),
            dim=dim,
            dtype=lower.dtype,
            device=lower.device,
        )
        if inherited_a.shape[1] > 0:
            inherited_lb = evaluate_affine_cut_candidates(
                inherited_a,
                inherited_b,
                lower,
                upper,
            )
            inherited_mask = inherited_mask & torch.isfinite(inherited_lb)
            inherited_mask = inherited_mask & torch.isfinite(inherited_b)
            inherited_mask = inherited_mask & torch.all(torch.isfinite(inherited_a), dim=-1)
            candidate_a = torch.cat((candidate_a, inherited_a), dim=1)
            candidate_b = torch.cat((candidate_b, inherited_b), dim=1)
            candidate_mask = torch.cat((candidate_mask, inherited_mask), dim=1)

    return _prune_cut_bundle(
        lower,
        upper,
        candidate_a,
        candidate_b,
        candidate_mask,
        mc_bundle_size=mc_bundle_size,
    )


def compute_mc_lower_bounds(
    lower: torch.Tensor,
    upper: torch.Tensor,
    interval_cost: Callable,
    num_cut_points: int = 3,
    mc_bundle_size: int = 8,
    hybrid_terms: list[tuple[str, float, int | None, int | None]] | None = None,
    sp_function=None,
    sp_symbols=None,
) -> torch.Tensor:
    """Compute McCormick lower bounds over a batch of boxes.

    When ``num_cut_points > 1``, the relaxation is rebuilt at each anchor and
    the resulting valid lower bounds are intersected by taking their maximum.
    """
    bounds, _, _, _ = compute_mc_lower_bounds_with_cut_state(
        lower,
        upper,
        interval_cost,
        num_cut_points=num_cut_points,
        mc_bundle_size=mc_bundle_size,
        hybrid_terms=hybrid_terms,
        sp_function=sp_function,
        sp_symbols=sp_symbols,
    )
    return bounds


def compute_interval_lower_bounds(
    lower: torch.Tensor,
    upper: torch.Tensor,
    interval_cost: Callable,
) -> torch.Tensor:
    """Compute interval lower bounds over a batch of boxes."""
    if len(lower) == 0:
        return torch.empty((0,), dtype=lower.dtype, device=lower.device)

    box_tuple = create_tensor_tuple(lower, upper)
    interval_values = interval_cost(box_tuple)
    return interval_values.lower


def compute_lower_bounds(
    lower: torch.Tensor,
    upper: torch.Tensor,
    interval_cost: Callable,
    bound_method: str = "mccormick",
    mc_cut_points: int = 3,
    mc_bundle_size: int = 8,
    hybrid_terms: list[tuple[str, float, int | None, int | None]] | None = None,
    sp_function=None,
    sp_symbols=None,
) -> torch.Tensor:
    """Dispatch lower-bound construction between interval and McCormick modes."""
    if bound_method == "interval":
        return compute_interval_lower_bounds(lower, upper, interval_cost)
    if bound_method == "mccormick":
        return compute_mc_lower_bounds(
            lower,
            upper,
            interval_cost,
            num_cut_points=mc_cut_points,
            mc_bundle_size=mc_bundle_size,
            hybrid_terms=hybrid_terms,
            sp_function=sp_function,
            sp_symbols=sp_symbols,
        )
    raise ValueError(
        f"Unsupported bound_method {bound_method!r}. Expected 'interval' or 'mccormick'."
    )


def build_lower_bound_fn(
    interval_cost: Callable,
    bound_method: str = "mccormick",
    mc_cut_points: int = 3,
    mc_bundle_size: int = 8,
    sp_function=None,
    sp_symbols=None,
) -> Callable[[torch.Tensor, torch.Tensor], torch.Tensor]:
    """Create one reusable lower-bound callable for the optimization loop."""
    if bound_method == "interval":
        return partial(compute_interval_lower_bounds, interval_cost=interval_cost)
    if bound_method == "mccormick":
        if not objective_supports_certified_mccormick(sp_function, sp_symbols):
            warnings.warn(
                "Unresolved symbolic Piecewise prevents certified McCormick "
                "bounds; falling back to interval lower bounds.",
                RuntimeWarning,
                stacklevel=2,
            )
            return partial(compute_interval_lower_bounds, interval_cost=interval_cost)
        hybrid_terms = _extract_hybrid_lower_bound_terms(sp_function, sp_symbols)
        return partial(
            compute_mc_lower_bounds,
            interval_cost=interval_cost,
            num_cut_points=mc_cut_points,
            mc_bundle_size=mc_bundle_size,
            hybrid_terms=hybrid_terms,
            sp_function=sp_function,
            sp_symbols=sp_symbols,
        )
    raise ValueError(
        f"Unsupported bound_method {bound_method!r}. Expected 'interval' or 'mccormick'."
    )


def append_pruned_boxes(
    active_lower: torch.Tensor,
    active_upper: torch.Tensor,
    active_bounds: torch.Tensor,
    candidate_lower: torch.Tensor,
    candidate_upper: torch.Tensor,
    lower_bound_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
    gub: torch.Tensor,
):
    """Append child boxes whose lower bounds do not exceed the incumbent."""
    if len(candidate_lower) == 0:
        return active_lower, active_upper, active_bounds

    candidate_bounds = lower_bound_fn(candidate_lower, candidate_upper)
    keep = candidate_bounds <= gub
    candidate_lower = candidate_lower[keep]
    candidate_upper = candidate_upper[keep]
    candidate_bounds = candidate_bounds[keep]

    if len(candidate_lower) == 0:
        return active_lower, active_upper, active_bounds

    return (
        torch.vstack((active_lower, candidate_lower)),
        torch.vstack((active_upper, candidate_upper)),
        torch.cat((active_bounds, candidate_bounds)),
    )


def refine_candidate_boxes(
    lower: torch.Tensor,
    upper: torch.Tensor,
    grad_fns=None,
    constraints: Callable | None = None,
    mins: torch.Tensor | None = None,
    maxes: torch.Tensor | None = None,
    constraint_map=None,
    domain_pruner: Callable[[torch.Tensor, torch.Tensor], tuple[torch.Tensor, torch.Tensor]] | None = None,
):
    """Apply feasibility and derivative pruning to a new batch of child boxes."""
    if domain_pruner is None:
        constraint_dependency_mask = build_constraint_dependency_mask(
            constraint_map,
            dim=lower.shape[1],
            device=lower.device,
        )
        domain_pruner = build_domain_pruner(
            grad_fn=grad_fns,
            constraints=constraints,
            mins=mins,
            maxes=maxes,
            constraint_dependency_mask=constraint_dependency_mask,
        )
    return domain_pruner(lower, upper)


def select_local_min_candidate(
    optimizer_rule: str,
    selected_lower: torch.Tensor,
    selected_upper: torch.Tensor,
    interval_cost: Callable,
    constraints: Callable | None,
    max_constraint_violation: float,
    npoints: int = 100,
    point_chunk_size: int | None = None,
):
    """Return the best incumbent candidate found inside the selected boxes."""
    if optimizer_rule == "points":
        return feasibility_via_points(
            selected_lower,
            selected_upper,
            constraints,
            interval_cost,
            npoints=npoints,
            max_constraint_violation=max_constraint_violation,
            point_chunk_size=point_chunk_size,
        )

    local_best = -1
    best_val = torch.tensor(float("inf"), dtype=selected_lower.dtype, device=selected_lower.device)
    for idx in range(len(selected_lower)):
        candidate_bounds = IntervalTensor(selected_lower[idx], selected_upper[idx])
        candidate = optim(
            interval_cost,
            lambda x: stack_constraint_values(constraints, x),
            candidate_bounds,
        )
        if isinstance(candidate, int):
            continue
        if point_is_feasible(candidate, constraints, max_constraint_violation):
            cand_val = interval_cost(candidate)
            if cand_val < best_val:
                best_val = cand_val
                local_best = candidate
    return local_best


def get_convergence_checker(convergence_criterion: str, epsilon: float):
    """Return a convergence predicate selected once before the optimization loop.
       Function is GPU-safe since it is called once at the start of the program
    """

    if convergence_criterion == "GUB":
        def check_convergence(current_gub, current_lb, current_lower, current_upper):
            return torch.abs(current_gub - current_lb) / torch.abs(current_gub) < epsilon

        return check_convergence
    if convergence_criterion in {"width", "diameter"}:
        def check_convergence(current_gub, current_lb, current_lower, current_upper):
            return convergence_width(current_lower, current_upper, epsilon)

        return check_convergence
    raise ValueError(
        f"Unsupported convergence_criterion {convergence_criterion!r}. "
        "Expected 'GUB', 'width', or 'diameter'."
    )


def build_constraint_bundle(problem, symbols, constraint_eps: float):
    """Compile deferred constraints into optimizer-ready inequality expressions.

    Equalities ``c(x)=0`` are converted into the pair ``c(x)-eps <= 0`` and
    ``-c(x)-eps <= 0`` so the optimizer enforces ``|c(x)| <= eps``. One-sided
    deferred inequalities are kept one-sided.
    """
    constraint_exprs = []
    senses = getattr(
        problem,
        "deferred_constraint_senses",
        ["eq"] * len(problem.deferred_constraints),
    )
    for constraint, sense in zip(problem.deferred_constraints, senses):
        if sense == "le":
            constraint_exprs.append(sp.simplify(constraint))
            continue
        constraint_exprs.append(sp.simplify(constraint - constraint_eps))
        constraint_exprs.append(sp.simplify(-constraint - constraint_eps))

    normalized_exprs = [
        problem._normalize_for_lambdify(expr) for expr in constraint_exprs
    ]
    constraint_fn = sp.lambdify(
        symbols,
        tuple(normalized_exprs),
        modules=problem._lambdify_modules(),
    )

    def constraints(x):
        """Evaluate all deferred inequality constraints in one batched call."""
        return stack_symbolic_outputs(constraint_fn(*x), x)

    constraint_map = {}
    for i, symbol in enumerate(symbols):
        constraint_map[i] = [
            j for j, expr in enumerate(constraint_exprs) if symbol in expr.free_symbols
        ]

    affine_a, affine_b = _extract_affine_constraint_data(constraint_exprs, symbols)
    constraints.constraint_exprs = tuple(constraint_exprs)
    constraints.constraint_symbols = tuple(symbols)
    constraints.affine_a = affine_a
    constraints.affine_b = affine_b

    return constraints, constraint_exprs, constraint_map
