import torch
from interval_analysis import IntervalTensor
from typing import Callable
#from torchmin import minimize_constr
#def test_log():
torch.set_default_dtype(torch.float64)
import torch
from functools import reduce
from torch.optim.optimizer import Optimizer
torch.use_deterministic_algorithms(True)
torch.manual_seed(0)
import math
import sympy as sp
import torch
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
#def test_sqrt():





















































import numpy as np
from scipy.optimize import linprog

def tighten_bounds_by_feasibility(lb, ub, tol=1e-9, verbose=True):
    """
    Tighten per-variable bounds by solving LPs:
      x_i_min = min x_i  s.t. Ax<=b, lb<=x<=ub
      x_i_max = max x_i  s.t. Ax<=b, lb<=x<=ub
    Then returns tightened bounds. This is safe: does not remove any feasible points.

    Returns:
      lb_new, ub_new, mins, maxs, spans, feasible
    """
    n = 13
    lb = np.asarray(lb, dtype=float).reshape(-1)
    ub = np.asarray(ub, dtype=float).reshape(-1)
    if lb.size != n or ub.size != n:
        raise ValueError("lb and ub must be length 13")
    if np.any(lb > ub):
        return lb, ub, None, None, None, False

    # bounds list for linprog
    bounds = []
    for i in range(n):
        lo = None if np.isneginf(lb[i]) else float(lb[i])
        hi = None if np.isposinf(ub[i]) else float(ub[i])
        bounds.append((lo, hi))

    # fixed constraints Ax <= b (your g1..g9)
    A = np.zeros((9, n), dtype=float)
    b = np.zeros(9, dtype=float)

    A[0, 0] = 2; A[0, 1] = 2; A[0, 9] = 1; A[0, 10] = 1; b[0] = 10.0
    A[1, 0] = 2; A[1, 2] = 2; A[1, 9] = 1; A[1, 10] = 1; b[1] = 10.0
    A[2, 1] = 2; A[2, 2] = 2; A[2, 10] = 1; A[2, 11] = 1; b[2] = 10.0
    A[3, 0] = -8; A[3, 9] = 1; b[3] = 0.0
    A[4, 1] = -8; A[4, 10] = 1; b[4] = 0.0
    A[5, 2] = -8; A[5, 11] = 1; b[5] = 0.0
    A[6, 3] = -2; A[6, 4] = -1; A[6, 9] = 1; b[6] = 0.0
    A[7, 5] = -2; A[7, 6] = -1; A[7, 10] = 1; b[7] = 0.0
    A[8, 7] = -2; A[8, 8] = -1; A[8, 11] = 1; b[8] = 0.0

    # quick feasibility check first (objective 0)
    r0 = linprog(np.zeros(n), A_ub=A, b_ub=b, bounds=bounds, method="highs")
    if not r0.success:
        if verbose:
            print("Domain infeasible:", r0.message)
        return lb, ub, None, None, None, False

    mins = np.full(n, np.nan)
    maxs = np.full(n, np.nan)

    for i in range(n):
        e = np.zeros(n); e[i] = 1.0

        rmin = linprog(e, A_ub=A, b_ub=b, bounds=bounds, method="highs")
        if not rmin.success:
            raise ValueError(f"min bound LP failed for x[{i}]: {rmin.message}")
        mins[i] = rmin.x[i]

        rmax = linprog(-e, A_ub=A, b_ub=b, bounds=bounds, method="highs")
        if not rmax.success:
            raise ValueError(f"max bound LP failed for x[{i}]: {rmax.message}")
        maxs[i] = rmax.x[i]

    # tighten
    lb_new = np.maximum(lb, mins)
    ub_new = np.minimum(ub, maxs)

    # numerical cleanup
    lb_new[np.abs(lb_new) < tol] = 0.0
    ub_new[np.abs(ub_new) < tol] = 0.0

    spans = ub_new - lb_new

    if verbose:
        fixed = np.where(spans <= tol)[0].tolist()
        #print("Fixed-by-feasibility vars (span <= tol):", fixed)
        # Uncomment if you want detailed ranges:
        # for i in range(n):
        #     #print(i, lb_new[i], ub_new[i], spans[i])

    return lb_new, ub_new, mins, maxs, spans, True

import numpy as np
from scipy.optimize import linprog

def solve_and_find_degenerate_vars(lb, ub, c, tol=1e-8, verbose=True):
    """
    All-in-one for your fixed constraint set (g1..g9) with n=13 variables.

    Solves:
        min c^T x
        s.t. A x <= b   (from g1..g9)
             lb <= x <= ub

    Then finds variable-wise ranges over the optimal face:
        {x : A x <= b, lb<=x<=ub, c^T x = z*}

    Inputs:
      lb, ub: numpy arrays length 13, or scalars, or None (unbounded). (NumPy only as requested.)
      c:      numpy array length 13 (objective).
      tol:    tolerance for declaring a variable "free" (max-min > tol).
      verbose: #print status.

    Returns dict with:
      - x_star: optimal point (13,)
      - z_star: optimal objective value (float)
      - mins: per-variable minimum over optimal set (13,)
      - maxs: per-variable maximum over optimal set (13,)
      - spans: maxs - mins (13,)
      - free_vars: list of indices i where spans[i] > tol
      - res: original linprog result
    """
    n = 13

    # ---------- expand lb/ub ----------
    def _to_array(x, name):
        if x is None:
            return None
        arr = np.asarray(x, dtype=float)
        if arr.shape == ():  # scalar
            return np.full(n, float(arr))
        if arr.shape[0] != n:
            raise ValueError(f"{name} must be scalar, length {n}, or None")
        return arr

    lb_arr = _to_array(lb, "lb")
    ub_arr = _to_array(ub, "ub")
    if lb_arr is None:
        lb_arr = np.full(n, -np.inf)
    if ub_arr is None:
        ub_arr = np.full(n, np.inf)

    if np.any(lb_arr > ub_arr):
        bad = np.where(lb_arr > ub_arr)[0].tolist()
        raise ValueError(f"Infeasible box bounds: lb > ub for indices {bad}")

    bounds = []
    for i in range(n):
        lo = None if np.isneginf(lb_arr[i]) else float(lb_arr[i])
        hi = None if np.isposinf(ub_arr[i]) else float(ub_arr[i])
        bounds.append((lo, hi))

    # ---------- build your A,b once ----------
    A = np.zeros((9, n), dtype=float)
    b = np.zeros(9, dtype=float)

    # g1: 2*x0 + 2*x1 + x9 + x10 <= 10
    A[0, 0] = 2; A[0, 1] = 2; A[0, 9] = 1; A[0, 10] = 1; b[0] = 10.0
    # g2: 2*x0 + 2*x2 + x9 + x10 <= 10
    A[1, 0] = 2; A[1, 2] = 2; A[1, 9] = 1; A[1, 10] = 1; b[1] = 10.0
    # g3: 2*x1 + 2*x2 + x10 + x11 <= 10
    A[2, 1] = 2; A[2, 2] = 2; A[2, 10] = 1; A[2, 11] = 1; b[2] = 10.0
    # g4: -8*x0 + x9 <= 0
    A[3, 0] = -8; A[3, 9] = 1; b[3] = 0.0
    # g5: -8*x1 + x10 <= 0
    A[4, 1] = -8; A[4, 10] = 1; b[4] = 0.0
    # g6: -8*x2 + x11 <= 0
    A[5, 2] = -8; A[5, 11] = 1; b[5] = 0.0
    # g7: -2*x3 - x4 + x9 <= 0
    A[6, 3] = -2; A[6, 4] = -1; A[6, 9] = 1; b[6] = 0.0
    # g8: -2*x5 - x6 + x10 <= 0
    A[7, 5] = -2; A[7, 6] = -1; A[7, 10] = 1; b[7] = 0.0
    # g9: -2*x7 - x8 + x11 <= 0
    A[8, 7] = -2; A[8, 8] = -1; A[8, 11] = 1; b[8] = 0.0

    # ---------- solve original LP ----------
    c = np.asarray(c, dtype=float).ravel()
    if c.shape[0] != n:
        raise ValueError(f"c must be length {n}")

    res = linprog(c, A_ub=A, b_ub=b, bounds=bounds, method="highs")
    if verbose:
        print("LP status:", res.status, "-", res.message)

    if not res.success:
        raise ValueError(f"LP solve failed: {res.message}")

    x_star = res.x
    z_star = float(c @ x_star)

    # If objective is (near) zero vector, "optimal face" is basically the whole feasible region.
    if np.linalg.norm(c, ord=np.inf) < 1e-15 and verbose:
        print("Note: c is (near) zero; every feasible point is optimal, so many variables may look 'degenerate'.")

    # ---------- find variable ranges over the optimal face c^T x = z* ----------
    A_eq = c.reshape(1, -1)
    b_eq = np.array([z_star], dtype=float)

    mins = np.full(n, np.nan)
    maxs = np.full(n, np.nan)

    for i in range(n):
        e = np.zeros(n); e[i] = 1.0

        rmin = linprog(e, A_ub=A, b_ub=b, A_eq=A_eq, b_eq=b_eq, bounds=bounds, method="highs")
        if not rmin.success:
            raise ValueError(f"Failed computing min for x[{i}]: {rmin.message}")
        mins[i] = rmin.x[i]

        rmax = linprog(-e, A_ub=A, b_ub=b, A_eq=A_eq, b_eq=b_eq, bounds=bounds, method="highs")
        if not rmax.success:
            raise ValueError(f"Failed computing max for x[{i}]: {rmax.message}")
        maxs[i] = rmax.x[i]

    spans = maxs - mins
    free_vars = np.where(spans > tol)[0].tolist()

    if verbose:
        print("Optimal objective z* =", z_star)
        print("Free (non-unique) variables at optimum:", free_vars)
        if free_vars:
            for i in free_vars:
                print(f"  x[{i}] in [{mins[i]:.6g}, {maxs[i]:.6g}]  (span {spans[i]:.6g})")

    return {
        "x_star": x_star.copy(),
        "z_star": z_star,
        "mins": mins,
        "maxs": maxs,
        "spans": spans,
        "free_vars": free_vars,
        "res": res,
    }






def constraints(x):

    c1 = 2*x[0] + 2*x[1] + x[9] + x[10] - 10

    c2 = 2*x[0] + 2*x[2] + x[9] + x[10] - 10

    c3 = 2*x[1] + 2*x[2] + x[10] + x[11] - 10

    c4 = -8*x[0] + x[9]

    c5 = -8*x[1] + x[10]

    c6 = -8*x[2] + x[11]

    c7 = -2*x[3] - x[4] + x[9]

    c8 = -2*x[5] - x[6] + x[10]

    c9 = -2*x[7] - x[8] + x[11]

    return [c1,c2,c3,c4,c5,c6,c7,c8,c9]

def g(x):

    g1 = 2*x[0] + 2*x[1] + x[9]  + x[10] - 10

    g2 = 2*x[0] + 2*x[2] + x[9]  + x[10] - 10

    g3 = 2*x[1] + 2*x[2] + x[10] + x[11] - 10

    g4 = -8*x[0] + x[9]

    g5 = -8*x[1] + x[10]

    g6 = -8*x[2] + x[11]

    g7 = -2*x[3] - x[4] + x[9]

    g8 = -2*x[5] - x[6] + x[10]

    g9 = -2*x[7] - x[8] + x[11]

    return torch.stack([g1, g2, g3, g4, g5, g6, g7, g8, g9])

def list_to_intervals(X: list):

    return [IntervalTensor.from_packed(x) for x in X]

def domain_diameter(lower,upper,eps):
    
    lengths = upper - lower
    #print(lengths)
    if(torch.all(lengths < eps)):
        return True
    ##print(lengths)
    return False
import numpy as np
from scipy.optimize import linprog

def find_feasible_point(lb, ub, tol=1e-9, verbose=True):
    """
    Find a feasible x for the fixed 9-constraint / 13-variable system (see user's g1..g9).
    Accepts lb, ub as numpy arrays (length 13) or scalars (applied to all variables).
    Returns:
        x : numpy.ndarray shape (13,)  -- feasible point (within tol)
    Raises:
        ValueError if no feasible point found (includes slack diagnostics).
    """
    n = 13

    # --- validate/expand lb, ub to arrays of length n ---
    def _to_array(x, name):
        if x is None:
            return None
        arr = np.asarray(x, dtype=float)
        if arr.shape == ():
            return np.full(n, float(arr))
        if arr.shape[0] != n:
            raise ValueError(f"{name} must be scalar or length {n}")
        return arr

    lb_arr = _to_array(lb, 'lb')
    ub_arr = _to_array(ub, 'ub')

    if lb_arr is None:
        lb_arr = np.full(n, -np.inf)
    if ub_arr is None:
        ub_arr = np.full(n, np.inf)

    if np.any(lb_arr > ub_arr):
        bad = np.where(lb_arr > ub_arr)[0].tolist()
        raise ValueError(f"Infeasible box bounds: lb > ub for variable indices {bad}")

    # Build bounds for linprog: replace +/-inf with None
    bounds = []
    for i in range(n):
        low = None if np.isneginf(lb_arr[i]) else float(lb_arr[i])
        high = None if np.isposinf(ub_arr[i]) else float(ub_arr[i])
        bounds.append((low, high))

    # --- Build A_ub, b_ub from your constraint list (g1..g9) ---
    # Constraints are of the form: sum coeff_i * x_i <= rhs

    A = np.zeros((9, n), dtype=float)
    b = np.zeros(9, dtype=float)

    # g1: 2*x0 + 2*x1 + x9 + x10 <= 10
    A[0, 0] = 2
    A[0, 1] = 2
    A[0, 9] = 1
    A[0, 10] = 1
    b[0] = 10.0

    # g2: 2*x0 + 2*x2 + x9 + x10 <= 10
    A[1, 0] = 2
    A[1, 2] = 2
    A[1, 9] = 1
    A[1, 10] = 1
    b[1] = 10.0

    # g3: 2*x1 + 2*x2 + x10 + x11 <= 10
    A[2, 1] = 2
    A[2, 2] = 2
    A[2, 10] = 1
    A[2, 11] = 1
    b[2] = 10.0

    # g4: -8*x0 + x9 <= 0
    A[3, 0] = -8
    A[3, 9] = 1
    b[3] = 0.0

    # g5: -8*x1 + x10 <= 0
    A[4, 1] = -8
    A[4, 10] = 1
    b[4] = 0.0

    # g6: -8*x2 + x11 <= 0
    A[5, 2] = -8
    A[5, 11] = 1
    b[5] = 0.0

    # g7: -2*x3 - x4 + x9 <= 0
    A[6, 3] = -2
    A[6, 4] = -1
    A[6, 9] = 1
    b[6] = 0.0

    # g8: -2*x5 - x6 + x10 <= 0
    A[7, 5] = -2
    A[7, 6] = -1
    A[7, 10] = 1
    b[7] = 0.0

    # g9: -2*x7 - x8 + x11 <= 0
    A[8, 7] = -2
    A[8, 8] = -1
    A[8, 11] = 1
    b[8] = 0.0

    # --- 1) Try pure feasibility with zero objective ---
    c = np.zeros(n, dtype=float)
    res = linprog(c, A_ub=A, b_ub=b, bounds=bounds, method='highs')

    if verbose:
        print("Pure feasibility linprog status:", res.status, "-", res.message)

    if res.success:
        x = res.x
        max_violation = float(np.max(np.maximum(A.dot(x) - b, 0.0))) if A.size else 0.0
        if verbose:
            print("max constraint violation (pure attempt):", max_violation)
        if max_violation <= tol:
            return x.copy()
        # else continue to slack test

    # --- 2) Slack-augmented LP: minimize sum(s) subject to A x - s <= b, s >= 0 ---
    m = A.shape[0]
    # New variable vector is [x (n), s (m)]
    c2 = np.hstack([np.zeros(n, dtype=float), np.ones(m, dtype=float)])  # minimize sum(s)
    # A_aug @ [x;s] <= b  where A_aug = [A  -I_m]
    A_aug = np.hstack([A, -np.eye(m, dtype=float)]) if m > 0 else np.zeros((0, n + m))
    b_aug = b.copy() if m > 0 else np.array([])

    # bounds for augmented variables: original x bounds + s bounds (s >= 0)
    bounds_aug = bounds + [(0.0, None) for _ in range(m)]

    res2 = linprog(c2, A_ub=A_aug, b_ub=b_aug, bounds=bounds_aug, method='highs')

    if verbose:
        print("Slack-minimizing linprog status:", res2.status, "-", res2.message)

    if not res2.success:
        raise ValueError(f"Solver failed for both pure feasibility and slack LP. Message: {res.message}; {res2.message}")

    x2 = res2.x[:n]
    s2 = res2.x[n:]
    max_s = float(np.max(s2)) if s2.size else 0.0
    sum_s = float(np.sum(s2)) if s2.size else 0.0
    max_violation_direct = float(np.max(np.maximum(A.dot(x2) - b, 0.0))) if A.size else 0.0

    if verbose:
        print(f"Slack results -> sum(s)={sum_s:.6g}, max(s)={max_s:.6g}, max_violation_direct={max_violation_direct:.6g}")

    if max_s <= tol and max_violation_direct <= tol:
        return x2.copy()

    # Not feasible within tolerance
    raise ValueError(
        f"No feasible x found within tol={tol}. "
        f"Slack LP returned sum(s)={sum_s:.6g}, max(s)={max_s:.6g}; direct max violation={max_violation_direct:.6g}."
    )

def convergence_criterion(lower,upper,epsilon):

    if domain_diameter(lower,upper) < epsilon:

        return True
    
def interval_cost(x):

    return (5*(x[0] + x[1] + x[2] + x[3]) - 5*(x[0]**2 + x[1]**2 + x[2]**2 + x[3]**2) - (x[4] + x[5] + x[6] + x[7] + x[8] + x[9] + x[10] + x[11] + x[12]))

def create_tensor_tuple(lower,upper):

    n = lower.shape[1]

    return tuple(IntervalTensor(lower[:,i],upper[:,i]) for i in range(n))

def optim(f,constraints,bounds,init_guess = None):

    rho = 1

    b = bounds.packed()
   ##print(b.shape)
    
    init_midpoint = torch.mean(b,axis = 1)
    if init_guess is None:
        x = init_midpoint.detach().clone()
    else:
        x = torch.tensor(init_guess)
    x.requires_grad_()

    lam = torch.ones((9,)).requires_grad_()

    x_l=torch.cat([bounds.lower,torch.zeros((9,))])

    x_u=torch.cat([bounds.upper,1e20*torch.ones((9,))])

    optimizer=LBFGSB([x,lam],lower_bound=x_l, upper_bound=x_u, history_size=100, max_iter=200, batch_mode=True,cost_use_gradient=True)
    # 200 & 100 also good
    for ci in range(100):

        def closure():

            optimizer.zero_grad()

            loss = f(x) + (torch.dot(lam,constraints(x))) + torch.sum(torch.max(torch.zeros(len(constraints(x))),torch.dot(lam,constraints(x))**2))*rho/2

            loss.backward()

            return loss
        rho *= 1.05
        optimizer.step(closure)
    print(f(x) + (torch.dot(lam,constraints(x))), lam)
    return x.detach().clone()


def rule_out_domains_cost(lower:torch.tensor,upper:torch.tensor,GUB: float,interval_cost) -> torch.tensor:

    L = create_tensor_tuple(lower,upper)
    
    costs = interval_cost(L)
    ##print(costs)
    rule_outs = costs.packed()

    mask = costs.lower <= GUB
    
    return lower[mask],upper[mask]



def rule_out_domains_constraints(lower:torch.tensor,upper:torch.tensor,constraints: Callable) -> torch.tensor:

    L = create_tensor_tuple(lower,upper)

    constrs = constraints(L)

    mask = torch.ones(size = (len(lower),),dtype = bool)

    for c in constrs:
        ##print(c.lower,c.upper)
        rule_outs = c.lower
        ##print(len(c.lower))
        #break
        mask &= (rule_outs <= 0)

    return lower[mask],upper[mask]
import torch

def structural_objective_lb(lower: torch.Tensor, upper: torch.Tensor) -> torch.Tensor:
    """
    Vectorized tight lower bound for:
      f = 5*sum_{i=0..3} (x_i - x_i^2) - sum_{j=4..12} x_j
    over box x in [lower, upper].

    Args:
      lower, upper: tensors of shape (domains, 13)

    Returns:
      lb: tensor of shape (domains,)
    """
    assert lower.shape == upper.shape and lower.shape[1] == 13

    # i = 0..3 (x1..x4 in your sympy naming)
    l = lower[:, :4]
    u = upper[:, :4]

    # min over endpoints because (x - x^2) is concave on R
    val_l = l - l * l
    val_u = u - u * u
    min_quad = torch.minimum(val_l, val_u)          # (domains, 4)
    quad_part = 5.0 * torch.sum(min_quad, dim=1)    # (domains,)

    # j = 4..12 (x5..x13): linear negative term => minimum achieved at upper bounds
    lin_part = torch.sum(upper[:, 4:], dim=1)       # (domains,)

    lb = quad_part - lin_part
    return lb


def sympy_grad_lambdas(expr, sym_vars,):

    grad_exprs = [sp.diff(expr, v) for v in sym_vars]

    grad_fns = [sp.lambdify(sym_vars, g, modules="torch") for g in grad_exprs]

    return grad_exprs, grad_fns

import torch

def rule_out_domains_derivatives(expr, vars, lower, upper, constraints, mins, maxes):
    """
    Prune boxes using per-variable slackness:
      For coordinate i, only require slackness (c.upper < 0) for constraints that involve x_i.

    A box is pruned if ∃ i such that:
      - all relevant constraints for x_i are strictly slack over the box,
      - x_i is interior w.r.t. global bounds for that coordinate,
      - ∂f/∂x_i interval excludes 0 over the box.
    """
    num_boxes = lower.shape[0]
    device = lower.device

    # Build interval tuple for all boxes
    L = create_tensor_tuple(lower, upper)

    # Evaluate constraints once: list length 9 of IntervalTensor-like
    consts = constraints(L)

    # Map variable index -> list of constraint indices (0-based) that involve that variable
    # Based on your constraint definitions:
    # c1: x0,x1,x9,x10
    # c2: x0,x2,x9,x10
    # c3: x1,x2,x10,x11
    # c4: x0,x9
    # c5: x1,x10
    # c6: x2,x11
    # c7: x3,x4,x9
    # c8: x5,x6,x10
    # c9: x7,x8,x11
    var_to_constraints = {
        0: [0, 1, 3],        # x0 in c1,c2,c4
        1: [0, 2, 4],        # x1 in c1,c3,c5
        2: [1, 2, 5],        # x2 in c2,c3,c6
        3: [6],              # x3 in c7
        4: [6],              # x4 in c7
        5: [7],              # x5 in c8
        6: [7],              # x6 in c8
        7: [8],              # x7 in c9
        8: [8],              # x8 in c9
        9: [0, 1, 3, 6],     # x9 in c1,c2,c4,c7
        10:[0, 1, 2, 4, 7],  # x10 in c1,c2,c3,c5,c8
        11:[2, 5, 8],        # x11 in c3,c6,c9
        12: [],              # x12 in no constraints (based on your constraints list)
    }

    # Gradient interval functions
    _, grad_fns = sympy_grad_lambdas(expr, vars)

    prune = torch.zeros(num_boxes, dtype=torch.bool, device=device)

    for i, fn in enumerate(grad_fns):
        grad = fn(*L)
        if isinstance(grad, int):
            continue

        lb = grad.lower
        ub = grad.upper

        # derivative excludes 0
        deriv_nonzero = (lb > 0) | (ub < 0)

        # variable i interior w.r.t global bounds on that coordinate
        interior_i = (lower[:, i] > mins[i]) & (upper[:, i] < maxes[i])

        # slackness only for constraints involving variable i
        rel = var_to_constraints.get(i, [])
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


def box_vertices(lower: torch.Tensor, upper: torch.Tensor):

    assert lower.ndim == 1 and upper.ndim == 1 and lower.shape == upper.shape

    n = lower.shape[0]

    device = lower.device

    # number of vertices
    m = 1 << n  # 2**n

    idx = torch.arange(m, device=device, dtype=torch.long).unsqueeze(1)  # (m,1)

    bits = ((idx >> torch.arange(n, device=device, dtype=torch.long)) & 1).to(torch.float32)

    vertices = lower + bits * (upper - lower)  # broadcasting shape (m,n)

    return vertices
import numpy as np
from scipy.optimize import linprog

def find_feasible_point(lb, ub, tol=1e-9, verbose=True):
    """
    Find a feasible x for the fixed 9-constraint / 13-variable system (see user's g1..g9).
    Accepts lb, ub as numpy arrays (length 13) or scalars (applied to all variables).
    Returns:
        x : numpy.ndarray shape (13,)  -- feasible point (within tol)
    Raises:
        ValueError if no feasible point found (includes slack diagnostics).
    """
    n = 13

    # --- validate/expand lb, ub to arrays of length n ---
    def _to_array(x, name):
        if x is None:
            return None
        arr = np.asarray(x, dtype=float)
        if arr.shape == ():
            return np.full(n, float(arr))
        if arr.shape[0] != n:
            raise ValueError(f"{name} must be scalar or length {n}")
        return arr

    lb_arr = _to_array(lb, 'lb')
    ub_arr = _to_array(ub, 'ub')

    if lb_arr is None:
        lb_arr = np.full(n, -np.inf)
    if ub_arr is None:
        ub_arr = np.full(n, np.inf)

    if np.any(lb_arr > ub_arr):
        bad = np.where(lb_arr > ub_arr)[0].tolist()
        raise ValueError(f"Infeasible box bounds: lb > ub for variable indices {bad}")

    # Build bounds for linprog: replace +/-inf with None
    bounds = []
    for i in range(n):
        low = None if np.isneginf(lb_arr[i]) else float(lb_arr[i])
        high = None if np.isposinf(ub_arr[i]) else float(ub_arr[i])
        bounds.append((low, high))

    # --- Build A_ub, b_ub from your constraint list (g1..g9) ---
    # Constraints are of the form: sum coeff_i * x_i <= rhs

    A = np.zeros((9, n), dtype=float)
    b = np.zeros(9, dtype=float)

    # g1: 2*x0 + 2*x1 + x9 + x10 <= 10
    A[0, 0] = 2
    A[0, 1] = 2
    A[0, 9] = 1
    A[0, 10] = 1
    b[0] = 10.0

    # g2: 2*x0 + 2*x2 + x9 + x10 <= 10
    A[1, 0] = 2
    A[1, 2] = 2
    A[1, 9] = 1
    A[1, 10] = 1
    b[1] = 10.0

    # g3: 2*x1 + 2*x2 + x10 + x11 <= 10
    A[2, 1] = 2
    A[2, 2] = 2
    A[2, 10] = 1
    A[2, 11] = 1
    b[2] = 10.0

    # g4: -8*x0 + x9 <= 0
    A[3, 0] = -8
    A[3, 9] = 1
    b[3] = 0.0

    # g5: -8*x1 + x10 <= 0
    A[4, 1] = -8
    A[4, 10] = 1
    b[4] = 0.0

    # g6: -8*x2 + x11 <= 0
    A[5, 2] = -8
    A[5, 11] = 1
    b[5] = 0.0

    # g7: -2*x3 - x4 + x9 <= 0
    A[6, 3] = -2
    A[6, 4] = -1
    A[6, 9] = 1
    b[6] = 0.0

    # g8: -2*x5 - x6 + x10 <= 0
    A[7, 5] = -2
    A[7, 6] = -1
    A[7, 10] = 1
    b[7] = 0.0

    # g9: -2*x7 - x8 + x11 <= 0
    A[8, 7] = -2
    A[8, 8] = -1
    A[8, 11] = 1
    b[8] = 0.0

    # --- 1) Try pure feasibility with zero objective ---
    c = np.zeros(n, dtype=float)
    res = linprog(c, A_ub=A, b_ub=b, bounds=bounds, method='highs')

    if verbose:
        print("Pure feasibility linprog status:", res.status, "-", res.message)

    if res.success:
        x = res.x
        max_violation = float(np.max(np.maximum(A.dot(x) - b, 0.0))) if A.size else 0.0
        if verbose:
            print("max constraint violation (pure attempt):", max_violation)
        if max_violation <= tol:
            return x.copy()
        # else continue to slack test

    # --- 2) Slack-augmented LP: minimize sum(s) subject to A x - s <= b, s >= 0 ---
    m = A.shape[0]
    # New variable vector is [x (n), s (m)]
    c2 = np.hstack([np.zeros(n, dtype=float), np.ones(m, dtype=float)])  # minimize sum(s)
    # A_aug @ [x;s] <= b  where A_aug = [A  -I_m]
    A_aug = np.hstack([A, -np.eye(m, dtype=float)]) if m > 0 else np.zeros((0, n + m))
    b_aug = b.copy() if m > 0 else np.array([])

    # bounds for augmented variables: original x bounds + s bounds (s >= 0)
    bounds_aug = bounds + [(0.0, None) for _ in range(m)]

    res2 = linprog(c2, A_ub=A_aug, b_ub=b_aug, bounds=bounds_aug, method='highs')

    if verbose:
        print("Slack-minimizing linprog status:", res2.status, "-", res2.message)

    if not res2.success:
        raise ValueError(f"Solver failed for both pure feasibility and slack LP. Message: {res.message}; {res2.message}")

    x2 = res2.x[:n]
    s2 = res2.x[n:]
    max_s = float(np.max(s2)) if s2.size else 0.0
    sum_s = float(np.sum(s2)) if s2.size else 0.0
    max_violation_direct = float(np.max(np.maximum(A.dot(x2) - b, 0.0))) if A.size else 0.0

    if verbose:
        print(f"Slack results -> sum(s)={sum_s:.6g}, max(s)={max_s:.6g}, max_violation_direct={max_violation_direct:.6g}")

    if max_s <= tol and max_violation_direct <= tol:
        return x2.copy()

    # Not feasible within tolerance
    raise ValueError(
        f"No feasible x found within tol={tol}. "
        f"Slack LP returned sum(s)={sum_s:.6g}, max(s)={max_s:.6g}; direct max violation={max_violation_direct:.6g}."
    )


# --------------------
# Example usage:
# --------------------
if __name__ == "__main__":
    # Example: simple box bounds (all variables between 0 and 10)
    lb = np.zeros(13)
    ub = np.full(13, 10.0)

    try:
        x_feas = find_feasible_point(lb, ub, tol=1e-8, verbose=True)
        #print("Feasible x:", x_feas)
    except ValueError as e:
        print("Feasibility failed:", e)



def main(X:IntervalTensor) -> "float":

    x1, x2, x3, x4, x5, x6, x7, x8, x9, x10, x11, x12,x13 = sp.symbols('x1 x2 x3 x4 x5 x6 x7 x8 x9 x10 x11 x12 x13', real=True)

    x = (x1, x2, x3, x4, x5, x6, x7, x8, x9, x10, x11, x12, x13)
    # MF1 = (2*x1 + 50*x5/3 + x7 + 10*x9/7 + x11 + x13 + 20000)/(2*x1 + x3 + 50*x5/3 + x7 + 10*x9/7 + x11 + x13 + 20000)
    # MF2 = ( 50*x5/3 + 10*x9/7 + x11 + x13 + 20000) / (50*x5/3 + x7 + 10*x9/7 + x11 + x13 + 20000)
    # MF3 = (10*x9/7 + x13 + 20000)/(10*x9/7 + x11 + x13 + 20000)
    # cost1 = MF1**-1.5935*185214*x1**.3322*x3**.2362*x4**.1079*5**.1616*10**-5.1 + (.2085*(.2*x2/10**3) + 2.509*(.2*x2/10**3)**.736 + .9744*(.2*x2/10**3)**-.229)*50**.93
    # cost2 = MF2**-1.5935*185214*x5**.3322*x7**.2362*x8**.1079*5**.1616*10**-5.1 + ((.2085*(.2*x6/10**3) + 2.509*(.2*x6/10**3)**.736 + .9744*(.2*x6/10**3)**-.229)*50**.93)
    # cost3 = MF3**-1.5935*185214*x9**.3322*x11**.2362*x12**.1079*10**-5.1 + ((.0705*(x10/10**2) - .1807*((x10/10**2)**-1.33) + 166.87*((x10/10**2)**.498))*10**-.07)
    # costin = (15822*(x13*10**3)**.786)*(10**-5.1)
    # costlau = 85*(3*(x3 + x7 + x11)/1000)**.460
    
    f = (
            (5*(x1 + x2 + x3 + x4) - 5*(x1**2 + x2**2 + x3**2 + x4**2) - (x5 + x13 + x6 + x7 + x8+ x9 + x10 + x11 + x12))
        )

    #GUB = torch.tensor([float("inf")])

    GUB = torch.tensor([0.])

    i = 0
    _,_,A,B,_,_ = tighten_bounds_by_feasibility(X.lower,X.upper)
    X = IntervalTensor(torch.tensor(A),torch.tensor(B))
    #print(interval_cost(create_tensor_tuple(X.lower.reshape(1,13),X.upper.reshape(1,13))))
    ##print(tighten_bounds_by_feasibility(X.lower,X.upper))
    #print(A,B)
    A,B = X.split_box_midpoint()
    mins,maxes = X.lower,X.upper
    #A,B = X.lower,X.upper
    converged = False
    
    A,B = rule_out_domains_cost(A,B,GUB,interval_cost)
    A,B = rule_out_domains_constraints(A,B,constraints)
    A,B = rule_out_domains_derivatives(f,(x),A,B,constraints,mins,maxes)

    while converged != True:
        #break
        tensors = create_tensor_tuple(A,B)

        costvec = interval_cost(tensors)

        lower = costvec.lower

        mask = torch.isfinite(lower)

        _,lind = lower[mask].min(dim = 0)

        index = torch.where(mask)[0][lind]
        #_,_,minies,maxies,_,_ = tighten_bounds_by_feasibility(A[index],B[index])
        var_bounds = IntervalTensor(A[index],B[index])
        ##print(var_bounds)
        mask = torch.ones((len(lower)),dtype = bool)
        #break
        mask[index] = False #This should certainly be changed later
        #break
        lower = lower[mask]

        A,B = A[mask],B[mask]

        #if i != 0:
            #feasible_points = feasibility_via_points(var_bounds,g)
        #break
        #local_min = optim_feasible(interval_cost,g,var_bounds)
        ##print()
        #else:

        #local_min = feasibility_via_points(var_bounds,g)
        #local_min = solve_convex_program(ev_x,var_bounds)
        #local_min = feasibility_via_points(var_bounds,ev_x,10000000)
        local_min = optim(interval_cost,g,var_bounds)
        print(g(local_min),local_min)
        ##print(local_min,interval_cost(local_min))
        if(isinstance(local_min,int)):

            print("not feasible")

        elif torch.any(torch.tensor(g(local_min)) > 0):

            print("not feasible by optimizer")
            try:
                lb = np.asarray(var_bounds.lower)
                ub = np.asarray(var_bounds.upper)
                x_feas = find_feasible_point(lb, ub, tol=1e-8, verbose=True)
                #print("Feasible x:", x_feas)
                res = optim(interval_cost,g,var_bounds,init_guess = x_feas)
                #print(torch.any(torch.tensor(g(res)) > 0))
                if(interval_cost(res) < GUB):
                    GUB = interval_cost(res)
            except ValueError as e:
                print("Feasibility failed:", e)
        else:
            if interval_cost(local_min) < GUB:
                ##print(interval_cost(local_min))
                GUB = interval_cost(local_min)
        mask = lower <= GUB
        #if(torch.isclose(GUB))
        #GUB = interval_cost_2(local_min)
        #print("GUB", GUB, "LB", costvec.lower[index])
        A,B = A[mask],B[mask]
        new_A, new_B = var_bounds.split_box_midpoint()

        #newcosts = interval_cost(create_tensor_tuple(new_A,new_B))

        #mask = newcosts.lower <= GUB

        #new_A,new_B = new_A[mask],new_B[mask]

        dL,dH = rule_out_domains_cost(new_A,new_B,GUB,interval_cost)
        #print(len(dL))
        dL2,dH2 = rule_out_domains_constraints(dL,dH,constraints)
        #print(len(dL2))
        dlf,dhf = rule_out_domains_derivatives(f,(x),dL2,dH2,constraints,mins,maxes)
        #print(len(dlf))
        ##print(len(dlf))
        A = torch.vstack((A,dlf))

        B = torch.vstack((B,dhf))

        #print(f"iteration {i} complete", domain_diameter(A,B,1),len(A))

        i+= 1

        converged = domain_diameter(A,B,.01)

        if converged:

            return A,B
if __name__ == "__main__":

    s = 13

    X = IntervalTensor(torch.tensor([.2,.2,.2,.2,0,0,0,0,0,0,0,0,0.]),torch.tensor([1.,1,1,1,1,1,1,1,1,100,100,100,1]))

    ##print(interval_cost(torch.tensor([1,1,1,1,1,1,1,1,1,3,3,3,1])))

    ##print(constraints(torch.tensor([1,1,1,1,1,1,1,1,1,3,3,3,1])))

    #X = IntervalTensor(torch.tensor([100.,4700,3000.,125,10,365,300,75,5,50,50,50,2.5]),torch.tensor([120,4900.,3500,150,100,370,380,100,50,200,200,70,4]))
    #tp = IntervalTensor(torch.tensor([100.,4715.25,3000.,125,10,369.99,300,75,5,50,50,50,2.5]),torch.tensor([100.001,4715.28,3000.02,125.002,10.0028,370,300.005,75.0046,5.00138,50.0046,50.0046,50.0074,2.50005]))
    ##print(rule_out_domains_constraints((tp.lower).reshape(1,13),(tp.upper).reshape(1,13),g2_v))
    ##print(g2_v
    # pt = torch.tensor([100.001,4715.25,3000.02,125.002,10.0028,370,300.005,75.0046,5.00138,50.0046,50.0046,50.0074,2.50005])
    # #print(interval_cost_2(pt))
    # #print(g2_v(pt))
    ##print(X)
    # test_mins_maxes()
    #A,B = main(X = X)
    #point = torch.tensor([.3,.5,.6])
    main(X = X)    # #print(interval_cost(x1,x2))
    # #print(constraints(1.,2.))
    # return_min_and_max(interval_cost,constraints,bounds)
    # #print(interval_cost(0,0))
    # Split the Box domain at the midpoint (so we need to think of a way to structure this properly)
    # Evaluate the cost function at each of the 2^n new domains
    # Select the domain with the current lowest (NON-Negative INF) bound as the incumbent interval
    # Local Optimization on the incumbent domain
    # Eliminate other domains! On the basis of: if their lower bound is higher than our incumbent upper bound, they have no feasible design
    # Eliminate other domains! On the basis of: the constraints cannot possibly be satisfied in this region
    # Eliminate other domains! On the basis of: The interval evaluation of the0 first order derivatves
    # Reinsert the remaining regions into the list of all possible incumbent domains
    # Evaluate stopping criterion
    # - Can use the diameter of the box or the distance between the local minima found! 









    # def return_min_and_max(f: Callable,g:Callable,bounds: IntervalTensor,n_var,n_consts,init_guess):
#     #init_guess = torch.mean(bounds.packed(),axis = 1)
#     #
#     lam = torch.zeros(size = (n_consts,),dtype = torch.float64)
#     x = init_guess.clone().detach().requires_grad_()
#     #
#     tol = 1e-5
#     eps = 100
#     nits = 1
#     it = 0
#     ##print(len(constraints(*init_guess)))
#     while it < nits:
       
#         L = f(x) + lam @ g(x)
#         grad_x = torch.autograd.grad(L, x, create_graph=True)[0]
#         H = torch.autograd.functional.hessian(lambda x_: f(x_) + lam @ g(x_), x)
#         J = torch.autograd.functional.jacobian(g, x)
#         ##print(H,J)
#         KKT = torch.zeros(n_var + n_consts, n_var + n_consts)
#         KKT[:n_var, :n_var] = H
#         KKT[:n_var, n_var:] = J.T
#         KKT[n_var:, :n_var] = J
#         rhs = torch.cat([-grad_x.detach(),-g(x).detach()])
#         delta,*_ = torch.linalg.lstsq(KKT, rhs)
#         eps = torch.linalg.norm(-g(x).detach())
#         dx = delta[:n_var]
#         dlam = delta[n_var:]
#         alpha = 1
#         new_x = x + alpha*dx
#         ##print(g(new_x))
#         # while not torch.all(g(new_x) <= 0.):
#         #     alpha *= .8
#         #     #print(g(new_x))
#         #     new_x = x + alpha*dx
#         for i in range(5):
#             ##print( dx*alpha )
#             if torch.all(g(new_x) <= 0.):
#                 break
#             else:
#                 alpha *= .8
                
#                 new_x = x + alpha*dx
#         #break
#         x = new_x

#         lam = lam + dlam
#         it += 1
#         ##print(g(x))
#         ##print(x + dx)
#         ##print(lam + dlam)
#         #if eps < tol:

#             ##print("Converged!", x, lam)
#     return x
# def optim_feasible(f,constraints,bounds):

#     rho = 1

#     b = bounds.packed()

#     int_midpoint = torch.mean(b,axis = 1)

#     x = int_midpoint.detach().clone()

#     x.requires_grad_()

#     lam = torch.ones((9,))

#     x_l=bounds.lower

#     x_u=bounds.upper

#     optimizer=LBFGSB([x],lower_bound=x_l, upper_bound=x_u, history_size=4, max_iter=5, batch_mode=True,cost_use_gradient=True)

#     for ci in range(1):

#         def closure():

#             optimizer.zero_grad()

#             loss = torch.sum(constraints(x)) + torch.sum(torch.max(torch.zeros((9,)),constraints(x)**2))*rho/2 

#             loss.backward()

#             return loss

#         optimizer.step(closure)

#     return x.detach().clone()
  # tl = .9*torch.tensor([1,1,1,1,1,1,1,1,1,3,3,3,1])
    # tu = torch.tensor([1,1,1,1,1,1,1,1,1,3.5,3.5,3.5,1])
    # test_interval_cost(tl,tu)
    # test_constraint_rule_out(tl,tu)
    # test_domain_derivative_rule_out(f,x,tl,tu,constraints,torch.tensor([1,1,1,1,1,1,1,1,1,3,3,3,1]),torch.tensor([0,0,0,0,0,0,0,0,0,0,0,0,0.]),torch.tensor([1.,1,1,1,1,1,1,1,1,5,5,5,1]))
    #A = A.reshape(1,13)

    #B = B.reshape(1,13)
# def feasibility_via_points(var_bounds,g,npoints = 3000000,):

#     domain = var_bounds.packed()

#     points = torch.rand(size = (npoints,domain.shape[0]))

#     points = domain[:,0] + points*(domain[:,1] - domain[:,0])

#     cst = interval_cost(points.T)

#     fsb = g(points.T)

#     msk = torch.all(fsb < torch.zeros((fsb.size())),dim = 0)

#     pts_eval = points[msk]

#     if(len(pts_eval) == 0):

#         return -1

#     _,ind = cst[msk].min(dim=0)

#     return pts_eval[ind]

# def solve_convex_program(constraints,bounds):

#     rho = 1

#     b = bounds.packed()

#     int_midpoint = torch.mean(b,axis = 1)

#     x = int_midpoint.detach().clone()

#     x.requires_grad_()

#     lam = torch.ones((9,))

#     x_l=bounds.lower

#     x_u=bounds.upper

#     optimizer=LBFGSB([x],lower_bound=x_l, upper_bound=x_u, history_size=400, max_iter=500, batch_mode=True,cost_use_gradient=True)

#     for ci in range(1000):

#         def closure():

#             optimizer.zero_grad()

#             loss = .5*(torch.relu(constraints(x)) @ torch.relu(constraints(x)))


#             loss.backward()

#             return loss

#         optimizer.step(closure)

#     return x.detach().clone()
def g_x(x):

    g1 = 2*x[0] + 2*x[1] + x[9]  + x[10] - 10

    g2 = 2*x[0] + 2*x[2] + x[9]  + x[10] - 10

    g3 = 2*x[1] + 2*x[2] + x[10] + x[11] - 10

    g4 = -8*x[0] + x[9]

    g5 = -8*x[1] + x[10]

    g6 = -8*x[2] + x[11]

    g7 = -2*x[3] - x[4] + x[9]

    g8 = -2*x[5] - x[6] + x[10]

    g9 = -2*x[7] - x[8] + x[11]

    def bound_constraints(x):

        constraints = []

        constraints.append(0.0 <= x[0:9])     # x >= 0  →  0 - x <= 0

        constraints.append(x[0:9] - 1.0)     # x <= 1  →  x - 1 <= 0

        # x[9:12] in [0, 100]
        constraints.append(0.0 - x[9:12])    # x >= 0

        constraints.append(x[9:12] - 100.0)  # x <= 100

        # x[12] in [0, 1]
        constraints.append(0.0 - x[12:13])   # keep shape consistent

        constraints.append(x[12:13] - 1.0)

        return constraints
    
    constraints = bound_constraints(x)

    return [g1,g2,g3,g4,g5,g6,g7,g8,g9] + constraints

# def bounds_vars(x,variable_bounds):

#     return variable_bounds.lower - x, x - variable_bounds.upper
# def bounded_vars(lower,upper,x):

#     return lower + (upper - lower)*torch.sigmoid(x)
# def test_interval_cost(lower,upper,):
#     lower = lower.reshape(1,13)
#     upper = upper.reshape(1,13)
#     L = create_tensor_tuple(lower,upper)
#     costvec = interval_cost(L)
#     ##print(costvec)
#     assert costvec.lower < 0
# # def test_constraint_rule_out(lower,upper):
# #     lower = lower.reshape(1,13)
# #     upper = upper.reshape(1,13)
# #     x,y = rule_out_domains_constraints(lower,upper,constraints)
# #     ##print(x,y)
# #     assert len(x) > 0
# #     assert len(y) > 0
# def test_domain_derivative_rule_out(expr,vars,lower,upper,constraints,x,mins,maxes):
#     lower = lower.reshape(1,13)
#     upper = upper.reshape(1,13)
#     x1,y = rule_out_domains_derivatives(expr,vars,lower,upper,constraints,x,mins,maxes)
#     ##print(x1,y)
#     assert len(x1) > 0
#     assert len(y) > 0





def cost(x1,x2,x3,x4,x5,x6,x7,x8,x9,x10,x11,x12,x13):
    MF1 = (2*x1 + 50*x5/3 + x7 + 10*x9/7 + x11 + x13 + 20000)/(2*x1 + x3 + 50*x5/3 + x7 + 10*x9/7 + x11 + x13 + 20000)
    MF2 = ( 50*x5/3 + 10*x9/7 + x11 + x13 + 20000) / (50*x5/3 + x7 + 10*x9/7 + x11 + x13 + 20000)
    MF3 = (10*x9/7 + x13 + 20000)/(10*x9/7 + x11 + x13 + 20000)
    cost1 = MF1**-1.5935*185214*x1**.3322*x3**.2362*x4**.1079*5**.1616*10**-5.1 + (.2085*(.2*x2/10**3) + 2.509*(.2*x2/10**3)**.736 + .9744*(.2*x2/10**3)**-.229)*50**.93
    cost2 = MF2**-1.5935*185214*x5**.3322*x7**.2362*x8**.1079*5**.1616*10**-5.1 + ((.2085*(.2*x6/10**3) + 2.509*(.2*x6/10**3)**.736 + .9744*(.2*x6/10**3)**-.229)*50**.93)
    cost3 = MF3**-1.5935*185214*x9**.3322*x11**.2362*(x12**.1079)*10**-5.1 + ((.0705*(x10/10**2) - .1807*((x10/10**2)**-1.33) + 166.87*((x10/10**2)**.498))*10**-.07)
    costin = (15822*(x13*10**3)**.786)*(10**-5.1)
    costlau = 85*(3*(x3 + x7 + x11)/1000)**.460
    return cost1 + cost2 + cost3 + costin + costlau

def interval_cost_2(x):
    return cost(
        x[0], x[1], x[2], x[3], x[4],
        x[5], x[6], x[7], x[8], x[9],
        x[10], x[11], x[12]
    )
def evaluate_constraints(x1,x2,x3,x4,x5,x6,x7,x8,x9,x10,x11,x12,x13):
    def constraint1(x1,x3):
        return 24*x1 - x3 
    def constraint2(x1,x3):
        return x3 - 32*x1
    def constraint3(x2,x3):
        return 240 - 200*x2/x3 
    def constraint4(x2,x3):
        return 200*x2/x3 - 320 
    def constraint5(x1,x2,x3,x5,x7,x9,x11,x13):
        return .2 - x2/(2*x1 + x3 + 50*x5/3 + x7 + 10*x9/7 + x11 + x13 + 20000)
    def constraint6(x1,x2,x3,x5,x7,x9,x11,x13):
       return  (x2/(2*x1 + x3 + 50*x5/3 + x7 + 10*x9/7 + x11 + x13 + 20000)) - 5
    def constraint7(x5,x7):
        return 50*x5/3 - x7
    def constraint8(x6,x7):
        return 240 - 250*x6/x7
    def constraint9(x6,x7):
        return 250*x6/x7 - 310
    def constraint10(x9,x11):
        return 10*x9 - x11
    def constraint11(x9,x11):
        return x11 - 90*x9/7
    def constraint12(x10,x11):
        return 300 - 300*x10/x11
    def constraint13(x10,x11):
        return 300*x10/x11 - 375
    ##print(constraint1(x1,x3))
    eval_list = torch.stack([constraint1(x1,x3),constraint2(x1,x3),constraint3(x2,x3),constraint4(x2,x3),constraint5(x1,x2,x3,x5,x7,x9,x11,x13),constraint6(x1,x2,x3,x5,x7,x9,x11,x13),constraint7(x5,x7),constraint8(x6,x7),constraint9(x6,x7),constraint10(x9,x11),constraint11(x9,x11),constraint12(x10,x11),constraint13(x10,x11)])
    return eval_list
def g2(x1,x2,x3,x4,x5,x6,x7,x8,x9,x10,x11,x12,x13):
    def constraint1(x1,x3):
        return 24*x1 - x3 
    def constraint2(x1,x3):
        return x3 - 32*x1 
    def constraint3(x2,x3):
        return 240 - 200*x2/x3 
    def constraint4(x2,x3):
        return 200*x2/x3 - 320 
    def constraint5(x1,x2,x3,x5,x7,x9,x11,x13):
        return .2 - (x2/(2*x1 + x3 + 50*x5/3 + x7 + 10*x9/7 + x11 + x13 + 20000))
    def constraint6(x1,x2,x3,x5,x7,x9,x11,x13):
       return  (x2/(2*x1 + x3 + 50*x5/3 + x7 + 10*x9/7 + x11 + x13 + 20000)) - 5 
    def constraint7(x5,x7):
        return 50*x5/3 - x7 
    def constraint8(x6,x7):
        return 240 - 250*x6/x7 
    def constraint9(x6,x7):
        return 250*x6/x7 - 310 
    def constraint10(x9,x11):
        return 10*x9 - x11 
    def constraint11(x9,x11):
        return x11 - 90*x9/7 
    def constraint12(x10,x11):
        return 300 - 300*x10/x11 
    def constraint13(x10,x11):
        return 300*x10/x11 - 375
    eval_list = [constraint1(x1,x3),constraint2(x1,x3),constraint3(x2,x3),constraint4(x2,x3),constraint5(x1,x2,x3,x5,x7,x9,x11,x13),constraint6(x1,x2,x3,x5,x7,x9,x11,x13),constraint7(x5,x7),constraint8(x6,x7),constraint9(x6,x7),constraint10(x9,x11),constraint11(x9,x11),constraint12(x10,x11),constraint13(x10,x11)]
    return eval_list
def g2_v(x):
    return g2(
        x[0], x[1], x[2], x[3], x[4],
        x[5], x[6], x[7], x[8], x[9],
        x[10], x[11], x[12]
    )
def ev_x(x):
    return evaluate_constraints(
        x[0], x[1], x[2], x[3], x[4],
        x[5], x[6], x[7], x[8], x[9],
        x[10], x[11], x[12]
    )
