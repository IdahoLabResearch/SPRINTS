import torch
from interval_analysis import IntervalTensor
from torch.optim.optimizer import Optimizer
torch.use_deterministic_algorithms(True)
seed = 0
torch.manual_seed(seed)
torch.mps.manual_seed(seed)
from typing import Callable
from functools import reduce
import math
import random
random.seed(15)
import sympy as sp
from interval_analysis import *
from mccormick import *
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























def rule_out_domains_derivatives(expr, vars, lower, upper, constraints, mins, maxes,var_to_constraints):
    '''
    Docstring for rule_out_domains_derivatives
    
    :param expr: Symbolic expression
    :param vars: Variables involved in the symbolic expression
    :param lower: current variable lower bounds
    :param upper: current variable upper bounds
    :param constraints: the same constraints used in the program.
    :param mins: box constraints general lower bound
    :param maxes: box constraints general upper bound
    :param var_to_constraints: a map (dict) that describes which variables are involved in which constraints.
    '''

    num_boxes = lower.shape[0]

    device = lower.device

    # Build interval tuple for all boxes
    L = create_tensor_tuple(lower, upper)

    # Evaluate constraints once: list length 9 of IntervalTensor-like
    if constraints is not None:
        consts = constraints(L)

    

    # Gradient interval functions
    _, grad_fns = sympy_grad_lambdas(expr, vars)
    #print(vars)
    prune = torch.zeros(num_boxes, dtype=torch.bool, device=device)

    for i, fn in enumerate(grad_fns):

        grad = fn(*L)

        if isinstance(grad, int):

            continue

        lb = grad.lower

        ub = grad.upper
        #print(lb,ub)
        # derivative excludes 0
        deriv_nonzero = (lb > 0) | (ub < 0)

        # variable i interior w.r.t global bounds on that coordinate
        interior_i = (lower[:, i] > mins[i]) & (upper[:, i] < maxes[i])

        # slackness only for constraints involving variable i
        if constraints is not None:
            rel = var_to_constraints.get(i, [])
        else:
            rel = []
        if len(rel) == 0:

            # no inequality constraints involve x_i -> if it's interior, KKT doesn't need multipliers from g

            slack_i = torch.ones(num_boxes, dtype=torch.bool, device=device)

        else:

            slack_i = torch.ones(num_boxes, dtype=torch.bool, device=device)

            for k in rel:

                slack_i &= (consts[k].upper < 0)

        prune |= (slack_i & interior_i & deriv_nonzero)

    keep = ~prune

    return lower[keep], upper[keep]

seed = 0
torch.manual_seed(seed)
torch.cuda.manual_seed_all(seed)
def sympy_grad_lambdas(expr, sym_vars,):

    grad_exprs = [sp.diff(expr, v) for v in sym_vars]

    grad_fns = [sp.lambdify(sym_vars, g, modules="torch") for g in grad_exprs]

    return grad_exprs, grad_fns
def optim(f,constraints,bounds,init_guess = None):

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

    L = create_tensor_tuple(lower,upper)
    #print(L)
    #print(L,type(L))
    costs = interval_cost(L)
    #print(costs)
    mask = costs.lower <= GUB
    
    return lower[mask],upper[mask]


def create_tensor_tuple(lower,upper):

    n = lower.shape[1]

    return tuple(IntervalTensor(lower[:,i],upper[:,i]) for i in range(n))

def rule_out_domains_constraints(lower:torch.tensor,upper:torch.tensor,constraints: Callable) -> torch.tensor:

    L = create_tensor_tuple(lower,upper)

    constrs = constraints(L)

    mask = torch.ones(size = (len(lower),),dtype = bool)

    for c in constrs:

        rule_outs = c.lower
        rule_outs_upper = c.upper
        mask &= (rule_outs <= 0) 
        mask &= (rule_outs_upper >= 0)
    return lower[mask],upper[mask]

def convergence_diameter(A,B,epsilon):
    if A.ndim != 2 or B.ndim != 2:
        raise ValueError(f"A and B must be 2D; got {A.shape=} {B.shape=}")
    if A.shape != B.shape:
        raise ValueError(f"A and B must have same shape; got {A.shape=} {B.shape=}")
    if A.shape[0] == 0:
        return False

    # Global possible range per variable across all active boxes.
    min_possible = torch.min(A, dim=0).values
    max_possible = torch.max(B, dim=0).values
    print(max_possible - min_possible)
    ranges = torch.abs(max_possible - min_possible)

    # Converged when every variable's global range is within epsilon.
    return bool(torch.max(ranges) < epsilon)

def convergence_eps(GUB,M,epsilon):

    if torch.abs(GUB-M)/torch.abs(GUB) < epsilon:

        return True
    
    return False
# def constraints(x):

#         c1 = 2*x[0] + 2*x[1] + x[9] + x[10] - 10

#         c2 = 2*x[0] + 2*x[2] + x[9] + x[10] - 10

#         c3 = 2*x[1] + 2*x[2] + x[10] + x[11] - 10

#         c4 = -8*x[0] + x[9]

#         c5 = -8*x[1] + x[10]

#         c6 = -8*x[2] + x[11]

#         c7 = -2*x[3] - x[4] + x[9]

#         c8 = -2*x[5] - x[6] + x[10]

#         c9 = -2*x[7] - x[8] + x[11]

#         return [c1,c2,c3,c4,c5,c6,c7,c8,c9]
# x1, x2, x3, x4, x5, x6, x7, x8, x9, x10, x11, x12,x13 = sp.symbols('x1 x2 x3 x4 x5 x6 x7 x8 x9 x10 x11 x12 x13', real=True)

# x = (x1, x2, x3, x4, x5, x6, x7, x8, x9, x10, x11, x12, x13)
# X = IntervalTensor(torch.tensor([.2,.2,.2,.2,0,0,0,0,0,0,0,0,0.]),torch.tensor([1.,1,1,1,1,1,1,1,1,7,7,7,1]))
# f = (
#             (5*(x1*x2*x3*x4) + 5*(x1**2*x2**2*x3**2*x4**2) - sp.log(x5*x13*x6*x7 * x8* x9 * x10 * x11 * x12))
#         )
# simple_func = (
#             (5*(x1+x2+x3+x4) - 5*(x1**2 + x2**2 + x3**2 + x4**2) - (x5 + x13 + x6 + x7 + x8 + x9 + x10 + x11 + x12))
#         )
# quadri_func = (
#             (5*(x1*x2*x3*x4) - 5*(x1**2*x2**2*x3**2*x4**2) - (x5*x13*x6*x7 * x8* x9 * x10 * x11 * x12))
#         )
# def simple_cost(x):
#     return (5*(x[0]+x[1]+x[2]+x[3]) - 5*(x[0]**2+x[1]**2+x[2]**2+x[3]**2) - (x[4] + x[5] + x[6] + x[7] + x[8] + x[9] + x[10] + x[11] + x[12]))
# def quadri_cost(x):
#     return (5*(x[0]*x[1]*x[2]*x[3]) - 5*(x[0]**2*x[1]**2*x[2]**2*x[3]**2) - (x[4] * x[5] * x[6] * x[7] * x[8] * x[9] * x[10] * x[11] * x[12]))
# def concave_cost(x):
#     return (5*(x[0]*x[1]*x[2]*x[3]) + 5*(x[0]**2*x[1]**2*x[2]**2*x[3]**2) - torch.log(x[4] * x[5] * x[6] * x[7] * x[8] * x[9] * x[10] * x[11] * x[12]))
# var_to_constraints = {
#                 0: [0, 1, 3],        # x0 in c1,c2,c4
#                 1: [0, 2, 4],        # x1 in c1,c3,c5
#                 2: [1, 2, 5],        # x2 in c2,c3,c6
#                 3: [6],              # x3 in c7
#                 4: [6],              # x4 in c7
#                 5: [7],              # x5 in c8
#                 6: [7],              # x6 in c8
#                 7: [8],              # x7 in c9
#                 8: [8],              # x8 in c9
#                 9: [0, 1, 3, 6],     # x9 in c1,c2,c4,c7
#                 10:[0, 1, 2, 4, 7],  # x10 in c1,c2,c3,c5,c8
#                 11:[2, 5, 8],        # x11 in c3,c6,c9
#                 12: [],              # x12 in no constraints
#                 },
# params = dict(X = X, 
#               symbols = x,
#               function = simple_func,
#               cost = simple_cost,
#               constraints = constraints,
#               constraint_map = var_to_constraints,
#                 optimizer_rule = "points",
#                 convergence_criterion = "GUB",
#                 epsilon = 1e-5,
#                 max_constraint_violation = 1e-5)


def split_boxes_multidim(lower_bounds, upper_bounds, n: int, split_points: int = 1):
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
    lower = torch.as_tensor(lower_bounds, dtype=torch.float64)
    upper = torch.as_tensor(upper_bounds, dtype=torch.float64, device=lower.device)

    if lower.ndim == 1:
        lower = lower.unsqueeze(0)
    if upper.ndim == 1:
        upper = upper.unsqueeze(0)

    if lower.shape != upper.shape:
        raise ValueError("lower_bounds and upper_bounds must have the same shape")
    if lower.ndim != 2:
        raise ValueError("bounds must be rank-2: (num_boxes, dim) or rank-1: (dim,)")
    if torch.any(lower > upper):
        raise ValueError("All lower bounds must be <= upper bounds")

    num_boxes, dim = lower.shape
    if n < 1:
        return lower.clone(), upper.clone()
    if int(split_points) < 1:
        raise ValueError(f"split_points must be >= 1, got {split_points}")

    k = min(int(n), dim)
    segments = int(split_points) + 1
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

    return sub_lower.reshape(num_boxes * num_children, dim), sub_upper.reshape(num_boxes * num_children, dim)

def split_boxes_finite(lower_bounds, upper_bounds, interval_cost: Callable, n: int = 1, max_iters: int = 64):
    """
    Repeatedly split boxes until all remaining boxes have finite interval-cost bounds.

    Parameters
    ----------
    lower_bounds : array-like or torch.Tensor
        Shape (num_boxes, dim) or (dim,)
    upper_bounds : array-like or torch.Tensor
        Shape (num_boxes, dim) or (dim,)
    interval_cost : Callable
        Interval-valued cost function used in this project.
    n : int
        Number of dimensions to split per iteration for each non-finite box.
    max_iters : int
        Safety cap on refinement rounds.

    Returns
    -------
    finite_lower : torch.Tensor
        Lower bounds for all boxes whose cost interval is finite.
    finite_upper : torch.Tensor
        Upper bounds for all boxes whose cost interval is finite.
    """
    lower = torch.as_tensor(lower_bounds, dtype=torch.float64)
    upper = torch.as_tensor(upper_bounds, dtype=torch.float64, device=lower.device)

    if lower.ndim == 1:
        lower = lower.unsqueeze(0)
    if upper.ndim == 1:
        upper = upper.unsqueeze(0)

    if lower.shape != upper.shape:
        raise ValueError("lower_bounds and upper_bounds must have the same shape")
    if lower.ndim != 2:
        raise ValueError("bounds must be rank-2: (num_boxes, dim) or rank-1: (dim,)")
    if torch.any(lower > upper):
        raise ValueError("All lower bounds must be <= upper bounds")

    active_lower = lower
    active_upper = upper
    finite_lower_chunks = []
    finite_upper_chunks = []

    for it in range(max_iters):
        print(f"split_boxes_finite iteration {it+1}")
        if len(active_lower) == 0:
            break

        costs = interval_cost(create_tensor_tuple(active_lower, active_upper))
        finite_mask = torch.isfinite(costs.lower) & torch.isfinite(costs.upper)

        if torch.any(finite_mask):
            finite_lower_chunks.append(active_lower[finite_mask])
            finite_upper_chunks.append(active_upper[finite_mask])

        if torch.all(finite_mask):
            active_lower = active_lower[:0]
            active_upper = active_upper[:0]
            break

        active_lower, active_upper = split_boxes_multidim(
            active_lower[~finite_mask], active_upper[~finite_mask], n=n
        )

    if len(active_lower) > 0:
        raise RuntimeError(
            f"split_boxes_finite reached max_iters={max_iters} with {len(active_lower)} non-finite boxes remaining"
        )

    if len(finite_lower_chunks) == 0:
        return lower[:0], upper[:0]

    return torch.vstack(finite_lower_chunks), torch.vstack(finite_upper_chunks)
