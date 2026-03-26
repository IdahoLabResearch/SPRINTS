"""Shared numerical utilities for interval and constrained optimization."""

import math
from functools import lru_cache, partial, reduce
from typing import Callable

import sympy as sp
import torch
from interval_analysis import IntervalTensor
from mccormick.mccormick import McCormickTensor, create_mc_tuple
from torch.optim.optimizer import Optimizer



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
        return f



















def sympy_grad_lambdas(expr, sym_vars,):
    """Return symbolic partial derivatives and one batched torch callable."""

    grad_exprs = tuple(sp.diff(expr, v) for v in sym_vars)
    grad_eval = sp.lambdify(sym_vars, grad_exprs, modules="torch")

    def grad_fn(*x):
        return stack_symbolic_outputs(grad_eval(*x), x)

    grad_fn.raw_eval = grad_eval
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

        for _ in range(150):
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

        for _ in range(150):
            def closure():

                optimizer.zero_grad()

                loss = f(x)

                loss.backward()

                return loss

            optimizer.step(closure)

        return x.detach().clone()
def create_tensor_tuple(lower,upper):
    """Convert packed box bounds into a tuple of per-variable ``IntervalTensor`` objects."""

    n = lower.shape[1]

    return tuple(IntervalTensor(lower[:,i],upper[:,i]) for i in range(n))


def stack_symbolic_outputs(values, x):
    """Stack lambdified symbolic outputs into tensors or ``IntervalTensor`` objects."""
    first_arg = x[0]
    if isinstance(first_arg, McCormickTensor) and isinstance(values, McCormickTensor):
        if (
            values.lower.ndim == first_arg.lower.ndim + 1
            and values.lower.shape[1:] == first_arg.lower.shape
        ):
            return values

    if isinstance(first_arg, IntervalTensor) and isinstance(values, IntervalTensor):
        if (
            values.lower.ndim == first_arg.lower.ndim + 1
            and values.lower.shape[1:] == first_arg.lower.shape
        ):
            return values

    if not isinstance(first_arg, IntervalTensor) and isinstance(values, torch.Tensor):
        like = first_arg if isinstance(first_arg, torch.Tensor) else torch.as_tensor(first_arg)
        if values.ndim == like.ndim + 1 and values.shape[1:] == like.shape:
            return values

    if isinstance(values, tuple):
        outputs = values
    elif isinstance(values, list):
        outputs = tuple(values)
    else:
        outputs = (values,)

    if len(outputs) == 0:
        return None

    if isinstance(first_arg, McCormickTensor):
        normalized = tuple(
            value
            if isinstance(value, McCormickTensor)
            else McCormickTensor.constant(value, n=first_arg.n, like=first_arg.x)
            for value in outputs
        )
        return McCormickTensor(
            lower=torch.stack(tuple(value.lower for value in normalized), dim=0),
            upper=torch.stack(tuple(value.upper for value in normalized), dim=0),
            x=torch.stack(tuple(value.x for value in normalized), dim=0),
            cv=torch.stack(tuple(value.cv for value in normalized), dim=0),
            cc=torch.stack(tuple(value.cc for value in normalized), dim=0),
            gcv=torch.stack(tuple(value.gcv for value in normalized), dim=0),
            gcc=torch.stack(tuple(value.gcc for value in normalized), dim=0),
            x_input=first_arg.x_input,
        )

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
        extracted = _extract_linear_row(expr, symbols)
        if extracted is None:
            continue
        coeff_row, bias = extracted
        rows.append(coeff_row)
        biases.append(bias)

    if not rows:
        return (
            torch.empty((0, len(symbols)), dtype=torch.float64),
            torch.empty((0,), dtype=torch.float64),
        )
    return (
        torch.tensor(rows, dtype=torch.float64),
        torch.tensor(biases, dtype=torch.float64),
    )


def _extract_linear_row(
    expr,
    symbols,
) -> tuple[list[float], float] | None:
    """Extract numeric coefficients for a linear SymPy expression."""
    try:
        poly = sp.Poly(sp.expand(expr), *symbols)
    except sp.PolynomialError:
        return None
    if poly.total_degree() > 1:
        return None

    rows = []
    for symbol in symbols:
        coeff = sp.simplify(poly.coeff_monomial(symbol))
        if coeff.free_symbols:
            return None
        rows.append(float(sp.N(coeff)))

    bias = sp.simplify(poly.coeff_monomial(1))
    if bias.free_symbols:
        return None
    return rows, float(sp.N(bias))


def _extract_linear_constraint_data(
    constraint_exprs,
    senses,
    symbols,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Extract linear constraints in standard LP form by original sense."""
    ub_rows = []
    ub_rhs = []
    eq_rows = []
    eq_rhs = []

    for expr, sense in zip(constraint_exprs, senses):
        extracted = _extract_linear_row(expr, symbols)
        if extracted is None:
            continue
        coeff_row, bias = extracted
        rhs = -bias
        if sense == "le":
            ub_rows.append(coeff_row)
            ub_rhs.append(rhs)
        else:
            eq_rows.append(coeff_row)
            eq_rhs.append(rhs)

    width = len(symbols)
    linear_a_ub = (
        torch.tensor(ub_rows, dtype=torch.float64)
        if ub_rows
        else torch.empty((0, width), dtype=torch.float64)
    )
    linear_b_ub = (
        torch.tensor(ub_rhs, dtype=torch.float64)
        if ub_rhs
        else torch.empty((0,), dtype=torch.float64)
    )
    linear_a_eq = (
        torch.tensor(eq_rows, dtype=torch.float64)
        if eq_rows
        else torch.empty((0, width), dtype=torch.float64)
    )
    linear_b_eq = (
        torch.tensor(eq_rhs, dtype=torch.float64)
        if eq_rhs
        else torch.empty((0,), dtype=torch.float64)
    )
    return linear_a_ub, linear_b_ub, linear_a_eq, linear_b_eq


def _normalize_box_batch(
    lower: torch.Tensor,
    upper: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, bool]:
    """Convert a single box or a batch of boxes into a 2-D aligned representation."""
    lower_t = lower if isinstance(lower, torch.Tensor) else torch.as_tensor(lower)
    if not lower_t.is_floating_point():
        lower_t = lower_t.to(dtype=torch.get_default_dtype())

    upper_t = upper if isinstance(upper, torch.Tensor) else torch.as_tensor(upper)
    upper_t = upper_t.to(dtype=lower_t.dtype, device=lower_t.device)

    if lower_t.shape != upper_t.shape:
        raise ValueError(
            "lower and upper must have the same shape, "
            f"got {tuple(lower_t.shape)} and {tuple(upper_t.shape)}"
        )

    squeeze_batch = False
    if lower_t.ndim == 1:
        lower_t = lower_t.unsqueeze(0)
        upper_t = upper_t.unsqueeze(0)
        squeeze_batch = True
    elif lower_t.ndim != 2:
        raise ValueError(
            "lower and upper must be shape (dim,) or (num_boxes, dim), "
            f"got {tuple(lower_t.shape)}"
        )

    return lower_t, upper_t, squeeze_batch


def _default_constraint_chunk_size(
    num_boxes: int,
    dim: int,
    num_constraints: int,
    dtype: torch.dtype,
    target_bytes: int = 16 * 1024 * 1024,
) -> int:
    """Pick a conservative chunk size when the caller leaves it unspecified."""
    if num_constraints <= 0:
        return 0

    bytes_per_element = torch.empty((), dtype=dtype).element_size()
    target_elements = max(1, target_bytes // bytes_per_element)
    box_extent = max(int(num_boxes) * int(dim), 1)
    chunk = max(1, target_elements // box_extent)
    return min(int(num_constraints), chunk)


# ---------------------------------------------------------------------------
# Core vectorized propagation
# ---------------------------------------------------------------------------

def _propagate_pass(
    lower: torch.Tensor,     # (B, D)
    upper: torch.Tensor,     # (B, D)
    a: torch.Tensor,         # (C, D)  — full constraint matrix
    b: torch.Tensor,         # (C,)
    tol: torch.Tensor,       # scalar
    feasible: torch.Tensor,  # (B,) bool
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Run one conservative Jacobi-style tightening sweep for a constraint chunk."""
    if lower.shape[0] == 0 or a.shape[0] == 0:
        return lower, upper, feasible

    B, _ = lower.shape
    device = lower.device
    dtype = lower.dtype

    pos_mask = a > 0   # (C, D)
    neg_mask = a < 0   # (C, D)
    nonzero_mask = pos_mask | neg_mask
    a_safe = torch.where(nonzero_mask, a, torch.ones_like(a))

    a_exp = a.unsqueeze(0)
    lo_exp = lower.unsqueeze(1)
    hi_exp = upper.unsqueeze(1)

    min_contrib = a_exp * torch.where(pos_mask.unsqueeze(0), lo_exp, hi_exp)
    min_contrib = min_contrib * nonzero_mask.unsqueeze(0)
    row_min = min_contrib.sum(dim=-1) + b.unsqueeze(0)  # (B, C)

    row_feasible = row_min <= tol
    new_feasible = feasible & row_feasible.all(dim=-1)  # (B,)

    row_min_for_propagation = torch.minimum(row_min, torch.zeros_like(row_min))
    others_min = row_min_for_propagation.unsqueeze(-1) - min_contrib
    candidate = -others_min / a_safe.unsqueeze(0)
    candidate = torch.where(nonzero_mask.unsqueeze(0), candidate, torch.zeros_like(candidate))

    pos_inf = torch.full((), float("inf"), dtype=dtype, device=device)
    neg_inf = torch.full((), float("-inf"), dtype=dtype, device=device)

    upper_cands = torch.where(
        pos_mask.unsqueeze(0) & new_feasible.view(B, 1, 1),
        candidate,
        pos_inf,
    )
    tightest_upper = upper_cands.min(dim=1).values

    lower_cands = torch.where(
        neg_mask.unsqueeze(0) & new_feasible.view(B, 1, 1),
        candidate,
        neg_inf,
    )
    tightest_lower = lower_cands.max(dim=1).values

    new_upper = torch.minimum(upper, tightest_upper)
    new_lower = torch.maximum(lower, tightest_lower)
    new_feasible = new_feasible & (new_lower <= new_upper + tol).all(dim=-1)

    return new_lower, new_upper, new_feasible


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def propagate_affine_box_domains(
    lower: torch.Tensor,
    upper: torch.Tensor,
    *,
    affine_a: torch.Tensor,
    affine_b: torch.Tensor,
    max_iter: int = 1,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Contract a box batch against affine constraints ``A x + b <= 0``.

    Parameters
    ----------
    lower, upper : Tensor
        Box bounds. Shape ``(D,)`` for a single box or ``(B, D)`` for a batch.
    affine_a : Tensor
        Constraint matrix of shape ``(C, D)`` or ``(D,)`` for a single constraint.
    affine_b : Tensor
        Constraint offsets, shape ``(C,)``.
    max_iter : int
        Maximum number of outer propagation sweeps.

    Returns
    -------
    lower, upper : Tensor
        Contracted bounds (same shape as input).
    feasible : Tensor
        Boolean mask; ``True`` for boxes not proven infeasible. Same batch shape.
    """
    lower_t, upper_t, squeeze = _normalize_box_batch(lower, upper)
    device = lower_t.device
    dtype = lower_t.dtype

    if max_iter < 1:
        raise ValueError(f"max_iter must be >= 1, got {max_iter}")
    tol_t = torch.full(
        (),
        math.sqrt(torch.finfo(dtype).eps),
        dtype=dtype,
        device=device,
    )

    a_t = torch.as_tensor(affine_a, dtype=dtype, device=device)
    b_t = torch.as_tensor(affine_b, dtype=dtype, device=device).reshape(-1)

    # --- Validation ---
    if a_t.numel() == 0:
        if b_t.numel() != 0:
            raise ValueError("affine_a is empty but affine_b is not.")
        feasible = (lower_t <= upper_t + tol_t).all(dim=-1)
        if squeeze:
            return lower_t.squeeze(0), upper_t.squeeze(0), feasible.squeeze(0)
        return lower_t, upper_t, feasible

    if a_t.ndim == 1:
        a_t = a_t.unsqueeze(0)
    if a_t.ndim != 2:
        raise ValueError(f"affine_a must be 2-D (C, D), got shape {tuple(a_t.shape)}")
    if a_t.shape[1] != lower_t.shape[1]:
        raise ValueError(
            f"affine_a dim {a_t.shape[1]} != box dim {lower_t.shape[1]}"
        )
    if b_t.numel() != a_t.shape[0]:
        raise ValueError(
            f"affine_a has {a_t.shape[0]} rows but affine_b has {b_t.numel()} entries"
        )

    if lower_t.shape[0] == 0:
        feasible = torch.empty(0, dtype=torch.bool, device=device)
        if squeeze:
            return lower_t.squeeze(0), upper_t.squeeze(0), feasible.squeeze(0)
        return lower_t, upper_t, feasible

    feasible = (lower_t <= upper_t + tol_t).all(dim=-1)

    C = a_t.shape[0]
    effective_chunk = _default_constraint_chunk_size(
        lower_t.shape[0],
        lower_t.shape[1],
        C,
        dtype,
    )
    effective_chunk = max(1, min(C, effective_chunk))

    def _max_abs_delta(current: torch.Tensor, previous: torch.Tensor) -> torch.Tensor:
        if current.numel() == 0:
            return torch.zeros((), dtype=dtype, device=device)
        return (current - previous).abs().max()

    for _ in range(max_iter):
        lo_prev = lower_t.clone()
        hi_prev = upper_t.clone()

        for c_start in range(0, C, effective_chunk):
            c_end = min(c_start + effective_chunk, C)
            a_chunk = a_t[c_start:c_end]
            b_chunk = b_t[c_start:c_end]

            lower_t, upper_t, feasible = _propagate_pass(
                lower_t, upper_t, a_chunk, b_chunk, tol_t, feasible
            )

        delta = torch.maximum(
            _max_abs_delta(lower_t, lo_prev),
            _max_abs_delta(upper_t, hi_prev),
        )
        if bool(delta <= tol_t) or not feasible.any().item():
            break
    if squeeze:
        return lower_t.squeeze(0), upper_t.squeeze(0), feasible.squeeze(0)

    return lower_t, upper_t, feasible


def propagate_constraint_boxes(
    lower: torch.Tensor,
    upper: torch.Tensor,
    constraints,
    max_iter: int = 100,
    feas_tol: float = 1e-8,
):
    """Contract a box batch using cached linear metadata when available."""
    linear_metadata = any(
        getattr(constraints, name, None) is not None
        for name in ("linear_a_ub", "linear_b_ub", "linear_a_eq", "linear_b_eq")
    )
    if linear_metadata:
        return tighten_linear_boxes_via_lp(
            lower,
            upper,
            linear_a_ub=getattr(constraints, "linear_a_ub", None),
            linear_b_ub=getattr(constraints, "linear_b_ub", None),
            linear_a_eq=getattr(constraints, "linear_a_eq", None),
            linear_b_eq=getattr(constraints, "linear_b_eq", None),
            max_iters=max_iter,
            feas_tol=feas_tol,
        )

    affine_a = getattr(constraints, "affine_a", None)
    affine_b = getattr(constraints, "affine_b", None)
    if affine_a is None or affine_b is None:
        lower_t, upper_t, squeeze_batch = _normalize_box_batch(lower, upper)
        tol_t = torch.full(
            (),
            100.0 * torch.finfo(lower_t.dtype).eps,
            dtype=lower_t.dtype,
            device=lower_t.device,
        )
        feasible_mask = torch.all(lower_t <= (upper_t + tol_t), dim=-1)
        if squeeze_batch:
            return lower_t.squeeze(0), upper_t.squeeze(0), feasible_mask.squeeze(0)
        return lower_t, upper_t, feasible_mask

    return propagate_affine_box_domains(
        lower,
        upper,
        affine_a=affine_a,
        affine_b=affine_b,
        max_iter=max_iter,
    )


def _as_linear_matrix(
    values,
    *,
    dim: int,
    dtype: torch.dtype,
    device,
) -> torch.Tensor:
    if values is None:
        return torch.empty((0, dim), dtype=dtype, device=device)
    tensor = torch.as_tensor(values, dtype=dtype, device=device)
    if tensor.numel() == 0:
        return torch.empty((0, dim), dtype=dtype, device=device)
    if tensor.ndim == 1:
        tensor = tensor.unsqueeze(0)
    if tensor.ndim != 2:
        raise ValueError(
            f"Expected a rank-2 linear constraint matrix, got shape {tuple(tensor.shape)}"
        )
    if tensor.shape[1] != dim:
        raise ValueError(
            f"Linear constraint matrix width {tensor.shape[1]} != box dim {dim}"
        )
    return tensor


def _as_linear_vector(
    values,
    *,
    length: int,
    dtype: torch.dtype,
    device,
) -> torch.Tensor:
    if values is None:
        return torch.empty((0,), dtype=dtype, device=device)
    tensor = torch.as_tensor(values, dtype=dtype, device=device).reshape(-1)
    if tensor.numel() == 0:
        return torch.empty((0,), dtype=dtype, device=device)
    if tensor.numel() != length:
        raise ValueError(
            f"Linear constraint vector has {tensor.numel()} entries, expected {length}"
        )
    return tensor


def _filter_constant_linear_rows(
    a: torch.Tensor,
    b: torch.Tensor,
    *,
    equality: bool,
    tol: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, bool]:
    """Drop zero rows and detect constant infeasibility."""
    if a.shape[0] == 0:
        return a, b, False

    zero_mask = torch.all(a.abs() <= tol, dim=1)
    if equality:
        infeasible = bool(torch.any(zero_mask & (b.abs() > tol)).item())
    else:
        infeasible = bool(torch.any(zero_mask & (b < -tol)).item())
    keep_mask = ~zero_mask
    return a[keep_mask], b[keep_mask], infeasible


def _scale_linear_rows(a: torch.Tensor, b: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Normalize linear rows to improve first-order LP stability."""
    if a.shape[0] == 0:
        return a, b
    scales = torch.linalg.vector_norm(a, ord=2, dim=1)
    scales = torch.where(scales > 0, scales, torch.ones_like(scales))
    return a / scales.unsqueeze(1), b / scales


def _linear_max_over_box(
    a: torch.Tensor,
    lower: torch.Tensor,
    upper: torch.Tensor,
) -> torch.Tensor:
    if a.shape[0] == 0:
        return torch.empty((lower.shape[0], 0), dtype=lower.dtype, device=lower.device)
    x_star = torch.where(a.unsqueeze(0) >= 0, upper.unsqueeze(1), lower.unsqueeze(1))
    return (a.unsqueeze(0) * x_star).sum(dim=-1)


def _linear_min_over_box(
    a: torch.Tensor,
    lower: torch.Tensor,
    upper: torch.Tensor,
) -> torch.Tensor:
    if a.shape[0] == 0:
        return torch.empty((lower.shape[0], 0), dtype=lower.dtype, device=lower.device)
    x_star = torch.where(a.unsqueeze(0) >= 0, lower.unsqueeze(1), upper.unsqueeze(1))
    return (a.unsqueeze(0) * x_star).sum(dim=-1)


def _build_combined_linear_inequalities(
    linear_a_ub: torch.Tensor,
    linear_b_ub: torch.Tensor,
    linear_a_eq: torch.Tensor,
    linear_b_eq: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Convert separate linear senses into one inequality system."""
    blocks_a = []
    blocks_b = []
    if linear_a_ub.shape[0] > 0:
        blocks_a.append(linear_a_ub)
        blocks_b.append(linear_b_ub)
    if linear_a_eq.shape[0] > 0:
        blocks_a.append(linear_a_eq)
        blocks_b.append(linear_b_eq)
        blocks_a.append(-linear_a_eq)
        blocks_b.append(-linear_b_eq)
    if not blocks_a:
        dim = linear_a_ub.shape[1] if linear_a_ub.ndim == 2 else linear_a_eq.shape[1]
        device = linear_a_ub.device if linear_a_ub.numel() > 0 else linear_a_eq.device
        dtype = linear_a_ub.dtype if linear_a_ub.numel() > 0 else linear_a_eq.dtype
        return (
            torch.empty((0, dim), dtype=dtype, device=device),
            torch.empty((0,), dtype=dtype, device=device),
        )
    return torch.cat(blocks_a, dim=0), torch.cat(blocks_b, dim=0)


def _solve_inequality_box_lp_pdhg(
    lower: torch.Tensor,
    upper: torch.Tensor,
    *,
    a_ub: torch.Tensor,
    b_ub: torch.Tensor,
    objective: torch.Tensor,
    max_iters: int,
    tol: float,
    initial_x: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Solve batched box-constrained LPs with inequality rows using PDHG."""
    if max_iters < 1:
        raise ValueError(f"max_iters must be >= 1, got {max_iters}")

    lower_t, upper_t, _ = _normalize_box_batch(lower, upper)
    batch_size, dim = lower_t.shape
    device = lower_t.device
    dtype = lower_t.dtype

    objective_t = torch.as_tensor(objective, dtype=dtype, device=device)
    if objective_t.ndim == 1:
        objective_t = objective_t.unsqueeze(0)
    if objective_t.ndim != 2 or objective_t.shape[1] != dim:
        raise ValueError(
            f"objective must have shape (k, {dim}), got {tuple(objective_t.shape)}"
        )
    num_objectives = objective_t.shape[0]

    if a_ub.shape[0] == 0:
        x_star = torch.where(
            objective_t.unsqueeze(0) >= 0,
            lower_t.unsqueeze(1),
            upper_t.unsqueeze(1),
        )
        zeros = torch.zeros(
            (batch_size, num_objectives),
            dtype=dtype,
            device=device,
        )
        converged = torch.ones(
            (batch_size, num_objectives),
            dtype=torch.bool,
            device=device,
        )
        return x_star, converged, zeros, zeros

    a_scaled, b_scaled = _scale_linear_rows(a_ub, b_ub)
    operator_bound = torch.linalg.vector_norm(a_scaled.reshape(-1), ord=2)
    step_scale = max(float(operator_bound.item()), 1.0)
    tau = torch.full((), 0.99 / step_scale, dtype=dtype, device=device)
    sigma = tau.clone()
    theta = torch.ones((), dtype=dtype, device=device)
    tol_t = torch.as_tensor(tol, dtype=dtype, device=device)

    if initial_x is None:
        x_seed = (lower_t + upper_t) / 2
    else:
        x_seed = torch.as_tensor(initial_x, dtype=dtype, device=device)
        if x_seed.ndim == 1:
            x_seed = x_seed.unsqueeze(0)
        if x_seed.shape != lower_t.shape:
            raise ValueError(
                f"initial_x must have shape {tuple(lower_t.shape)}, got {tuple(x_seed.shape)}"
            )
        x_seed = torch.minimum(torch.maximum(x_seed, lower_t), upper_t)

    x = x_seed.unsqueeze(1).expand(batch_size, num_objectives, dim).clone()
    x_bar = x.clone()
    dual = torch.zeros(
        (batch_size, num_objectives, a_scaled.shape[0]),
        dtype=dtype,
        device=device,
    )
    objective_batch = objective_t.unsqueeze(0).expand(batch_size, -1, -1)
    lower_batch = lower_t.unsqueeze(1)
    upper_batch = upper_t.unsqueeze(1)

    residual = torch.full(
        (batch_size, num_objectives),
        float("inf"),
        dtype=dtype,
        device=device,
    )
    change = residual.clone()

    for _ in range(max_iters):
        dual = torch.relu(
            dual
            + sigma
            * (torch.matmul(x_bar, a_scaled.transpose(0, 1)) - b_scaled.view(1, 1, -1))
        )

        x_prev = x
        gradient = objective_batch + torch.matmul(dual, a_scaled)
        x = torch.minimum(
            torch.maximum(x - tau * gradient, lower_batch),
            upper_batch,
        )
        x_bar = x + theta * (x - x_prev)

        residual = torch.relu(
            torch.matmul(x, a_scaled.transpose(0, 1)) - b_scaled.view(1, 1, -1)
        ).amax(dim=-1)
        change = (x - x_prev).abs().amax(dim=-1)
        if bool(torch.all((residual <= tol_t) & (change <= tol_t)).item()):
            break

    converged = (residual <= tol_t) & (change <= tol_t)
    return x, converged, residual, change


def _phase_one_slack_upper_bound(
    lower: torch.Tensor,
    upper: torch.Tensor,
    *,
    linear_a_ub: torch.Tensor,
    linear_b_ub: torch.Tensor,
    linear_a_eq: torch.Tensor,
    linear_b_eq: torch.Tensor,
) -> torch.Tensor:
    """Compute a safe box-wise upper bound for the phase-I slack variable."""
    device = lower.device
    dtype = lower.dtype
    max_violation = torch.zeros((lower.shape[0],), dtype=dtype, device=device)

    if linear_a_ub.shape[0] > 0:
        ub_violation = _linear_max_over_box(linear_a_ub, lower, upper) - linear_b_ub.view(1, -1)
        max_violation = torch.maximum(max_violation, ub_violation.amax(dim=1))
    if linear_a_eq.shape[0] > 0:
        eq_min = _linear_min_over_box(linear_a_eq, lower, upper) - linear_b_eq.view(1, -1)
        eq_max = _linear_max_over_box(linear_a_eq, lower, upper) - linear_b_eq.view(1, -1)
        eq_violation = torch.maximum(eq_min.abs(), eq_max.abs()).amax(dim=1)
        max_violation = torch.maximum(max_violation, eq_violation)

    return torch.clamp(max_violation, min=1.0)


def tighten_linear_boxes_via_lp(
    lower: torch.Tensor,
    upper: torch.Tensor,
    *,
    linear_a_ub: torch.Tensor | None,
    linear_b_ub: torch.Tensor | None,
    linear_a_eq: torch.Tensor | None,
    linear_b_eq: torch.Tensor | None,
    max_iters: int = 1000,
    feas_tol: float = 1e-8,
    bound_tol: float = 1e-7,
    objective_chunk_size: int = 16,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Tighten box bounds to the box hull of the linear feasible region."""
    lower_t, upper_t, squeeze = _normalize_box_batch(lower, upper)
    device = lower_t.device
    dtype = lower_t.dtype
    batch_size, dim = lower_t.shape

    feas_tol_t = torch.as_tensor(feas_tol, dtype=dtype, device=device)
    bound_tol_t = torch.as_tensor(bound_tol, dtype=dtype, device=device)
    feasible_mask = torch.all(lower_t <= (upper_t + feas_tol_t), dim=-1)

    if batch_size == 0:
        empty = torch.empty((0,), dtype=torch.bool, device=device)
        if squeeze:
            return lower_t.squeeze(0), upper_t.squeeze(0), empty.squeeze(0)
        return lower_t, upper_t, empty

    linear_a_ub_t = _as_linear_matrix(
        linear_a_ub,
        dim=dim,
        dtype=dtype,
        device=device,
    )
    linear_b_ub_t = _as_linear_vector(
        linear_b_ub,
        length=linear_a_ub_t.shape[0],
        dtype=dtype,
        device=device,
    )
    linear_a_eq_t = _as_linear_matrix(
        linear_a_eq,
        dim=dim,
        dtype=dtype,
        device=device,
    )
    linear_b_eq_t = _as_linear_vector(
        linear_b_eq,
        length=linear_a_eq_t.shape[0],
        dtype=dtype,
        device=device,
    )

    linear_a_ub_t, linear_b_ub_t, ub_constant_infeasible = _filter_constant_linear_rows(
        linear_a_ub_t,
        linear_b_ub_t,
        equality=False,
        tol=feas_tol_t,
    )
    linear_a_eq_t, linear_b_eq_t, eq_constant_infeasible = _filter_constant_linear_rows(
        linear_a_eq_t,
        linear_b_eq_t,
        equality=True,
        tol=feas_tol_t,
    )
    if ub_constant_infeasible or eq_constant_infeasible:
        feasible_mask = torch.zeros((batch_size,), dtype=torch.bool, device=device)
        if squeeze:
            return lower_t.squeeze(0), upper_t.squeeze(0), feasible_mask.squeeze(0)
        return lower_t, upper_t, feasible_mask

    if linear_a_ub_t.shape[0] == 0 and linear_a_eq_t.shape[0] == 0:
        if squeeze:
            return lower_t.squeeze(0), upper_t.squeeze(0), feasible_mask.squeeze(0)
        return lower_t, upper_t, feasible_mask

    phase_slack_upper = _phase_one_slack_upper_bound(
        lower_t,
        upper_t,
        linear_a_ub=linear_a_ub_t,
        linear_b_ub=linear_b_ub_t,
        linear_a_eq=linear_a_eq_t,
        linear_b_eq=linear_b_eq_t,
    )
    phase_lower = torch.cat(
        (lower_t, torch.zeros((batch_size, 1), dtype=dtype, device=device)),
        dim=1,
    )
    phase_upper = torch.cat((upper_t, phase_slack_upper.unsqueeze(1)), dim=1)
    phase_objective = torch.zeros((1, dim + 1), dtype=dtype, device=device)
    phase_objective[0, -1] = 1.0

    phase_rows = []
    phase_rhs = []
    if linear_a_ub_t.shape[0] > 0:
        phase_rows.append(
            torch.cat(
                (
                    linear_a_ub_t,
                    -torch.ones((linear_a_ub_t.shape[0], 1), dtype=dtype, device=device),
                ),
                dim=1,
            )
        )
        phase_rhs.append(linear_b_ub_t)
    if linear_a_eq_t.shape[0] > 0:
        slack_column = -torch.ones((linear_a_eq_t.shape[0], 1), dtype=dtype, device=device)
        phase_rows.append(torch.cat((linear_a_eq_t, slack_column), dim=1))
        phase_rhs.append(linear_b_eq_t)
        phase_rows.append(torch.cat((-linear_a_eq_t, slack_column), dim=1))
        phase_rhs.append(-linear_b_eq_t)

    phase_a = torch.cat(phase_rows, dim=0)
    phase_b = torch.cat(phase_rhs, dim=0)
    phase_solution, phase_converged, phase_residual, _phase_change = _solve_inequality_box_lp_pdhg(
        phase_lower,
        phase_upper,
        a_ub=phase_a,
        b_ub=phase_b,
        objective=phase_objective,
        max_iters=max_iters,
        tol=feas_tol,
        initial_x=torch.cat(
            (
                (lower_t + upper_t) / 2,
                phase_slack_upper.unsqueeze(1),
            ),
            dim=1,
        ),
    )
    phase_solution = phase_solution[:, 0, :]
    phase_converged = phase_converged[:, 0]
    phase_residual = phase_residual[:, 0]
    slack_value = phase_solution[:, -1]
    known_feasible = phase_converged & (phase_residual <= feas_tol_t) & (slack_value <= feas_tol_t)
    known_infeasible = phase_converged & (phase_residual <= feas_tol_t) & (slack_value > feas_tol_t)
    feasible_mask = feasible_mask & ~known_infeasible

    tightened_lower = lower_t.clone()
    tightened_upper = upper_t.clone()
    active_indices = torch.nonzero(known_feasible, as_tuple=False).flatten()
    if active_indices.numel() > 0:
        combined_a, combined_b = _build_combined_linear_inequalities(
            linear_a_ub_t,
            linear_b_ub_t,
            linear_a_eq_t,
            linear_b_eq_t,
        )
        identity = torch.eye(dim, dtype=dtype, device=device)
        objectives = torch.cat((identity, -identity), dim=0)
        chunk_size = 2 * dim if objective_chunk_size is None else max(int(objective_chunk_size), 1)
        feasible_seed = phase_solution[active_indices, :-1]
        active_lower = lower_t[active_indices]
        active_upper = upper_t[active_indices]

        for start in range(0, 2 * dim, chunk_size):
            end = min(start + chunk_size, 2 * dim)
            objective_chunk = objectives[start:end]
            solution_chunk, converged_chunk, residual_chunk, change_chunk = _solve_inequality_box_lp_pdhg(
                active_lower,
                active_upper,
                a_ub=combined_a,
                b_ub=combined_b,
                objective=objective_chunk,
                max_iters=max_iters,
                tol=feas_tol,
                initial_x=feasible_seed,
            )
            success_mask = converged_chunk & (residual_chunk <= feas_tol_t) & (change_chunk <= bound_tol_t)
            for local_idx, objective_idx in enumerate(range(start, end)):
                variable_idx = objective_idx % dim
                successful_boxes = torch.nonzero(success_mask[:, local_idx], as_tuple=False).flatten()
                if successful_boxes.numel() == 0:
                    continue
                global_indices = active_indices[successful_boxes]
                candidate_values = solution_chunk[successful_boxes, local_idx, variable_idx]
                if objective_idx < dim:
                    tightened_lower[global_indices, variable_idx] = torch.maximum(
                        tightened_lower[global_indices, variable_idx],
                        candidate_values - bound_tol_t,
                    )
                else:
                    tightened_upper[global_indices, variable_idx] = torch.minimum(
                        tightened_upper[global_indices, variable_idx],
                        candidate_values + bound_tol_t,
                    )

        invalid_mask = torch.any(tightened_lower > (tightened_upper + bound_tol_t), dim=-1) & feasible_mask
        tightened_lower[invalid_mask] = lower_t[invalid_mask]
        tightened_upper[invalid_mask] = upper_t[invalid_mask]

    if squeeze:
        return tightened_lower.squeeze(0), tightened_upper.squeeze(0), feasible_mask.squeeze(0)
    return tightened_lower, tightened_upper, feasible_mask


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
    """Prune boxes with one shared McCormick-aware symbolic evaluation."""
    if len(lower) == 0:
        if return_keep_mask:
            keep = torch.empty((0,), dtype=torch.bool, device=lower.device)
            return lower, upper, keep
        return lower, upper

    num_boxes, dim = lower.shape
    device = lower.device
    keep = torch.ones(num_boxes, dtype=torch.bool, device=device)

    consts = (
        _evaluate_pruning_bounds(constraints, lower, upper, unpack=False)
        if constraints is not None
        else None
    )
    if consts is not None:
        keep &= torch.all(consts.lower <= 0, dim=0)

    if grad_fn is not None and mins is not None and maxes is not None and bool(torch.any(keep)):
        grad_lower = lower[keep]
        grad_upper = upper[keep]
        grads = _evaluate_pruning_bounds(grad_fn, grad_lower, grad_upper, unpack=True)
        if grads is None:
            raise RuntimeError(
                "McCormick and interval gradient evaluation both failed."
            )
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


def active_variable_diameters(lower: torch.Tensor, upper: torch.Tensor) -> torch.Tensor:
    """Return the span of each variable across all active boxes."""
    if len(lower) == 0:
        return torch.empty((0,), dtype=upper.dtype, device=upper.device)

    return upper.max(dim=0).values - lower.min(dim=0).values


def convergence_width(A, B, epsilon):
    """Check convergence by requiring every active box width to be <= epsilon."""
    if len(A) == 0:
        return True
    box_widths = B - A
    return bool(torch.all(box_widths <= epsilon))


@lru_cache(maxsize=64)
def _cached_child_indices(k: int, segments: int) -> torch.Tensor:
    if k == 0:
        return torch.zeros((1, 0), dtype=torch.long)
    num_children = segments ** k
    child_ids = torch.arange(num_children, dtype=torch.long)
    powers = segments ** torch.arange(k, dtype=torch.long)
    return ((child_ids[:, None] // powers[None, :]) % segments).clone()


def split_boxes_multidim(
    lower_bounds,
    upper_bounds,
    n: int,
    split_points: int = 1,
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
    Returns
    -------
    sub_lower : torch.Tensor
        Stacked lower bounds with shape
        (num_boxes * (split_points+1)^k, dim), where k=min(n, dim).
    sub_upper : torch.Tensor
        Stacked upper bounds with shape
        (num_boxes * (split_points+1)^k, dim), where k=min(n, dim).
    """
    lower = lower_bounds if isinstance(lower_bounds, torch.Tensor) else torch.as_tensor(lower_bounds)
    if not lower.is_floating_point():
        lower = lower.to(dtype=torch.get_default_dtype())
    lower = torch.atleast_2d(lower)
    upper = upper_bounds if isinstance(upper_bounds, torch.Tensor) else torch.as_tensor(upper_bounds)
    upper = torch.atleast_2d(upper.to(dtype=lower.dtype, device=lower.device))

    num_boxes, dim = lower.shape
    k = min(max(int(n), 0), dim)
    if num_boxes == 0 or k == 0:
        return lower.clone(), upper.clone()

    segments = max(int(split_points), 1) + 1
    num_children = segments ** k

    widths = upper - lower
    split_dims = torch.topk(widths, k=k, dim=1).indices
    split_codes = _cached_child_indices(k, segments).to(device=lower.device)

    sub_lower = lower.repeat_interleave(num_children, dim=0)
    sub_upper = upper.repeat_interleave(num_children, dim=0)
    repeated_codes = split_codes.repeat(num_boxes, 1)

    for rank in range(k):
        dim_idx = split_dims[:, rank]
        repeated_dim_idx = dim_idx.repeat_interleave(num_children)
        split_l = lower.gather(1, dim_idx.unsqueeze(1)).repeat_interleave(num_children, dim=0).squeeze(1)
        split_u = upper.gather(1, dim_idx.unsqueeze(1)).repeat_interleave(num_children, dim=0).squeeze(1)
        segment_width = (split_u - split_l) / segments
        child_code = repeated_codes[:, rank].to(dtype=lower.dtype)
        row_idx = torch.arange(sub_lower.shape[0], device=lower.device)
        sub_lower[row_idx, repeated_dim_idx] = split_l + child_code * segment_width
        sub_upper[row_idx, repeated_dim_idx] = split_l + (child_code + 1.0) * segment_width

    return sub_lower, sub_upper


def split_boxes_multidim_golden(
    lower_bounds,
    upper_bounds,
    n: int,
    split_points: int = 1,
):
    """Split boxes with one golden-section cut per selected dimension."""
    if int(split_points) != 1:
        raise ValueError(
            "split_boxes_multidim_golden requires split_points == 1."
        )

    lower = lower_bounds if isinstance(lower_bounds, torch.Tensor) else torch.as_tensor(lower_bounds)
    if not lower.is_floating_point():
        lower = lower.to(dtype=torch.get_default_dtype())
    lower = torch.atleast_2d(lower)
    upper = upper_bounds if isinstance(upper_bounds, torch.Tensor) else torch.as_tensor(upper_bounds)
    upper = torch.atleast_2d(upper.to(dtype=lower.dtype, device=lower.device))

    num_boxes, dim = lower.shape
    k = min(max(int(n), 0), dim)
    if num_boxes == 0 or k == 0:
        return lower.clone(), upper.clone()

    segments = 2
    num_children = segments ** k
    tau = torch.tensor(
        (math.sqrt(5.0) - 1.0) / 2.0,
        dtype=lower.dtype,
        device=lower.device,
    )

    widths = upper - lower
    split_dims = torch.topk(widths, k=k, dim=1).indices
    split_codes = _cached_child_indices(k, segments).to(device=lower.device)

    sub_lower = lower.repeat_interleave(num_children, dim=0)
    sub_upper = upper.repeat_interleave(num_children, dim=0)
    repeated_codes = split_codes.repeat(num_boxes, 1)

    for rank in range(k):
        dim_idx = split_dims[:, rank]
        repeated_dim_idx = dim_idx.repeat_interleave(num_children)
        split_l = lower.gather(1, dim_idx.unsqueeze(1)).repeat_interleave(num_children, dim=0).squeeze(1)
        split_u = upper.gather(1, dim_idx.unsqueeze(1)).repeat_interleave(num_children, dim=0).squeeze(1)
        cut = split_l + tau * (split_u - split_l)
        child_code = repeated_codes[:, rank].to(dtype=torch.long)
        row_idx = torch.arange(sub_lower.shape[0], device=lower.device)
        sub_lower[row_idx, repeated_dim_idx] = torch.where(child_code == 0, split_l, cut)
        sub_upper[row_idx, repeated_dim_idx] = torch.where(child_code == 0, cut, split_u)

    return sub_lower, sub_upper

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


def _stack_pruning_bounds(values, x) -> IntervalTensor | torch.Tensor | None:
    """Normalize symbolic outputs into interval-style bounds for pruning."""
    if values is None:
        return None

    reference = x[0]
    if isinstance(values, tuple):
        outputs = values
    elif isinstance(values, list):
        outputs = tuple(values)
    else:
        outputs = (values,)

    if len(outputs) == 0:
        return None

    if isinstance(reference, McCormickTensor):
        x_lo = torch.stack(tuple(component.lower for component in x), dim=-1)
        x_hi = torch.stack(tuple(component.upper for component in x), dim=-1)
        anchor = torch.stack(tuple(component.x for component in x), dim=-1)
        like = reference.lower
        lower_parts = []
        upper_parts = []
        for value in outputs:
            if isinstance(value, McCormickTensor):
                candidate_lower, candidate_upper = value.bound_over_box(
                    anchor,
                    x_lo,
                    x_hi,
                )
                candidate_lower = torch.where(
                    torch.isfinite(candidate_lower),
                    candidate_lower,
                    value.lower,
                )
                candidate_upper = torch.where(
                    torch.isfinite(candidate_upper),
                    candidate_upper,
                    value.upper,
                )
                lower_parts.append(torch.maximum(candidate_lower, value.lower))
                upper_parts.append(torch.minimum(candidate_upper, value.upper))
            elif isinstance(value, IntervalTensor):
                lower_parts.append(value.lower)
                upper_parts.append(value.upper)
            else:
                tensor_value = (
                    value
                    if isinstance(value, torch.Tensor)
                    else torch.full_like(like, float(value))
                )
                lower_parts.append(tensor_value)
                upper_parts.append(tensor_value)

        return IntervalTensor(
            torch.stack(lower_parts, dim=0),
            torch.stack(upper_parts, dim=0),
        )

    if any(isinstance(value, IntervalTensor) for value in outputs):
        if isinstance(reference, IntervalTensor):
            like = reference.lower
        else:
            like = reference if isinstance(reference, torch.Tensor) else torch.as_tensor(reference)

        lower_parts = []
        upper_parts = []
        for value in outputs:
            if isinstance(value, IntervalTensor):
                lower_parts.append(value.lower)
                upper_parts.append(value.upper)
            else:
                tensor_value = (
                    value
                    if isinstance(value, torch.Tensor)
                    else torch.full_like(like, float(value))
                )
                lower_parts.append(tensor_value)
                upper_parts.append(tensor_value)

        return IntervalTensor(
            torch.stack(lower_parts, dim=0),
            torch.stack(upper_parts, dim=0),
        )

    if isinstance(reference, McCormickTensor):
        like = reference.lower
        normalized = tuple(
            value if isinstance(value, torch.Tensor) else torch.full_like(like, float(value))
            for value in outputs
        )
        stacked = torch.stack(normalized, dim=0)
        return IntervalTensor(stacked, stacked)

    stacked = stack_symbolic_outputs(outputs, x)
    if stacked is None:
        return None
    if isinstance(stacked, IntervalTensor):
        return stacked
    return IntervalTensor(stacked, stacked)


def _evaluate_pruning_bounds(
    fn: Callable,
    lower: torch.Tensor,
    upper: torch.Tensor,
    *,
    unpack: bool,
) -> IntervalTensor | torch.Tensor | None:
    """Prefer McCormick bounds for symbolic pruning, with interval fallback."""
    mc_anchor = (lower + upper) / 2
    mc_tuple = create_mc_tuple(lower, upper, mc_anchor)
    raw_eval = getattr(fn, "raw_eval", None)
    try:
        if callable(raw_eval):
            values = raw_eval(*mc_tuple)
        else:
            values = fn(*mc_tuple) if unpack else fn(mc_tuple)
    except (AttributeError, TypeError, NotImplementedError):
        values = None
    else:
        bounds = _stack_pruning_bounds(values, mc_tuple)
        if bounds is not None:
            return bounds

    interval_tuple = create_tensor_tuple(lower, upper)
    interval_values = fn(*interval_tuple) if unpack else fn(interval_tuple)
    return _stack_pruning_bounds(interval_values, interval_tuple)


def feasibility_via_points(
    lower: torch.Tensor | IntervalTensor,
    upper: torch.Tensor | None,
    constraints: Callable | None,
    interval_cost: Callable,
    npoints: int = 3000000,
    max_constraint_violation: float = 0.0,
    catch_feasible: bool = False,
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

    widths = upper - lower
    samples_per_domain = total_points
    total_samples = num_domains * samples_per_domain
    bytes_per_element = torch.empty((), dtype=lower.dtype).element_size()
    target_bytes = 16 * 1024 * 1024
    batch_size = max(1, target_bytes // (max(dim, 1) * bytes_per_element))
    batch_size = min(total_samples, batch_size)

    best_point = None
    best_cost = torch.full((), float("inf"), dtype=lower.dtype, device=lower.device)
    feasible_chunks: list[torch.Tensor] = []

    for start in range(0, total_samples, batch_size):
        end = min(start + batch_size, total_samples)
        domain_idx = torch.arange(start, end, device=lower.device)
        domain_idx = torch.div(
            domain_idx,
            samples_per_domain,
            rounding_mode="floor",
        )
        points = torch.rand(
            (end - start, dim),
            dtype=lower.dtype,
            device=lower.device,
        )
        points_flat = lower[domain_idx] + points * widths[domain_idx]

        costs = interval_cost(points_flat.T)
        values = stack_constraint_values(constraints, points_flat.T)
        tol = torch.as_tensor(
            max_constraint_violation, dtype=costs.dtype, device=costs.device
        )
        feasible_mask = torch.all(values <= tol, dim=0)
        if not feasible_mask.any().item():
            continue

        feasible_costs = costs[feasible_mask]
        feasible_points = points_flat[feasible_mask]
        if catch_feasible:
            feasible_chunks.append(feasible_points.detach().cpu())
        best_idx = feasible_costs.argmin(dim=0)
        candidate_cost = feasible_costs[best_idx]
        if bool(candidate_cost < best_cost):
            best_cost = candidate_cost
            best_point = feasible_points[best_idx]

    if catch_feasible:
        if feasible_chunks:
            captured_feasible = torch.cat(feasible_chunks, dim=0)
        else:
            captured_feasible = torch.empty((0, dim), dtype=lower.dtype)
        if best_point is None:
            return -1, captured_feasible
        return best_point, captured_feasible

    if best_point is None:
        return -1
    return best_point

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


def _sanitize_mc_candidate_bounds(
    cut_a: torch.Tensor,
    cut_b: torch.Tensor,
    candidate_lb: torch.Tensor,
    fallback_lb: torch.Tensor,
) -> torch.Tensor:
    invalid = ~torch.isfinite(candidate_lb)
    invalid = invalid | torch.any(~torch.isfinite(cut_a), dim=-1)
    invalid = invalid | ~torch.isfinite(cut_b)
    safe_bounds = torch.where(invalid, fallback_lb, candidate_lb)
    return torch.maximum(safe_bounds, fallback_lb)


def compute_mc_lower_bounds(
    lower: torch.Tensor,
    upper: torch.Tensor,
    interval_cost: Callable,
) -> torch.Tensor:
    """Compute scalar certified McCormick lower bounds from one midpoint anchor."""
    if len(lower) == 0:
        return torch.empty((0,), dtype=lower.dtype, device=lower.device)

    anchor = (lower + upper) / 2
    mc_tuple = create_mc_tuple(lower, upper, anchor)
    mc_value = interval_cost(mc_tuple)
    (cut_a, cut_b), _ = mc_value.cut_coeffs(anchor)
    candidate_lb = evaluate_affine_cut_candidates(
        cut_a,
        cut_b,
        lower,
        upper,
    )
    return _sanitize_mc_candidate_bounds(
        cut_a,
        cut_b,
        candidate_lb,
        mc_value.lower,
    )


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


def build_lower_bound_fn(
    interval_cost: Callable,
    bound_method: str = "mccormick",
) -> Callable[[torch.Tensor, torch.Tensor], torch.Tensor]:
    """Create one reusable lower-bound callable for the optimization loop."""
    if bound_method == "interval":
        return partial(compute_interval_lower_bounds, interval_cost=interval_cost)
    if bound_method == "mccormick":
        return partial(
            compute_mc_lower_bounds,
            interval_cost=interval_cost,
        )
    raise ValueError(
        f"Unsupported bound_method {bound_method!r}. Expected 'interval' or 'mccormick'."
    )


def select_local_min_candidate(
    optimizer_rule: str,
    selected_lower: torch.Tensor,
    selected_upper: torch.Tensor,
    interval_cost: Callable,
    constraints: Callable | None,
    max_constraint_violation: float,
    npoints: int = 100,
    catch_feasible: bool = False,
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
            catch_feasible=catch_feasible,
        )

    local_best = -1
    best_val = torch.tensor(float("inf"), dtype=selected_lower.dtype, device=selected_lower.device)
    feasible_chunks: list[torch.Tensor] = []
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
            if catch_feasible:
                feasible_chunks.append(candidate.detach().reshape(1, -1).cpu())
            cand_val = interval_cost(candidate)
            if cand_val < best_val:
                best_val = cand_val
                local_best = candidate
    if catch_feasible:
        if feasible_chunks:
            captured_feasible = torch.cat(feasible_chunks, dim=0)
        else:
            captured_feasible = torch.empty(
                (0, selected_lower.shape[1]),
                dtype=selected_lower.dtype,
            )
        return local_best, captured_feasible
    return local_best


def get_convergence_checker(epsilon: float):
    """Return the combined incumbent-gap or box-width convergence predicate."""
    epsilon = float(epsilon)

    def check_convergence(current_gub, current_lb, current_lower, current_upper):
        finite_gap = bool((torch.isfinite(current_gub) & torch.isfinite(current_lb)).item())
        if finite_gap:
            scale = torch.maximum(torch.abs(current_gub), torch.ones_like(current_gub))
            gap_converged = bool(torch.abs(current_gub - current_lb) / scale < epsilon)
        else:
            gap_converged = False
        width_converged = convergence_width(current_lower, current_upper, epsilon)
        return gap_converged or width_converged

    return check_convergence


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
    linear_a_ub, linear_b_ub, linear_a_eq, linear_b_eq = _extract_linear_constraint_data(
        problem.deferred_constraints,
        senses,
        symbols,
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

    constraints.raw_eval = constraint_fn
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
    constraints.linear_a_ub = linear_a_ub
    constraints.linear_b_ub = linear_b_ub
    constraints.linear_a_eq = linear_a_eq
    constraints.linear_b_eq = linear_b_eq

    return constraints, constraint_exprs, constraint_map
