import torch
from interval_analysis import IntervalTensor
from typing import Callable
from torchmin import minimize_constr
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
       return  x2/(2*x1 + x3 + 50*x5/3 + x7 + 10*x9/7 + x11 + x13 + 20000) - 5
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
    #print(constraint1(x1,x3))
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
def constvec(x):
    return evaluate_constraints(
        x[0], x[1], x[2], x[3], x[4],
        x[5], x[6], x[7], x[8], x[9],
        x[10], x[11], x[12]
    )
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

def list_to_intervals(X: list):

    return [IntervalTensor.from_packed(x) for x in X]

def domain_diameter(lower,upper):

    mins = torch.min(lower,0)[0]

    maxes = torch.max(upper,0)[0]

    lengths = maxes-mins

    return torch.prod(lengths)

def convergence_criterion(lower,upper,epsilon):

    if domain_diameter(lower,upper) < epsilon:

        return True
    
def interval_cost(x):

    return (5*(x[0] + x[1] + x[2] + x[3]) - 5*(x[0]**2 + x[1]**2 + x[2]**2 + x[3]**2) - (x[4] + x[5] + x[6] + x[7] + x[8] + x[9] + x[10] + x[11] + x[12]))

def create_tensor_tuple(lower,upper):

    n = lower.shape[1]

    return tuple(IntervalTensor(lower[:,i],upper[:,i]) for i in range(n))

def optim(f,constraints,bounds):

    rho = 1

    b = bounds.packed()

    init_midpoint = torch.mean(b,axis = 1)

    x = init_midpoint.detach().clone()

    x.requires_grad_()

    lam = torch.ones((13,))

    x_l=torch.cat([bounds.lower,torch.zeros((13,))])

    x_u=torch.cat([bounds.upper,1e20*torch.ones((13,))])

    optimizer=LBFGSB([x,lam],lower_bound=x_l, upper_bound=x_u, history_size=4, max_iter=5, batch_mode=True,cost_use_gradient=True)

    for ci in range(1):

        def closure():

            optimizer.zero_grad()

            loss = f(x) + (torch.dot(lam,constraints(x))) + torch.sum(torch.max(torch.zeros(len(constraints(x))),constraints(x)**2))*rho/2

            loss.backward()

            return loss

        optimizer.step(closure)

    return x.detach().clone()

def optim_feasible(f,constraints,bounds):

    rho = 1

    b = bounds.packed()

    int_midpoint = torch.mean(b,axis = 1)

    x = int_midpoint.detach().clone()

    x.requires_grad_()

    lam = torch.ones((9,))

    x_l=bounds.lower

    x_u=bounds.upper

    optimizer=LBFGSB([x],lower_bound=x_l, upper_bound=x_u, history_size=4, max_iter=5, batch_mode=True,cost_use_gradient=True)

    for ci in range(1):

        def closure():

            optimizer.zero_grad()

            loss = torch.sum(constraints(x)) + torch.sum(torch.max(torch.zeros((9,)),constraints(x)**2))*rho/2 

            loss.backward()

            return loss

        optimizer.step(closure)

    return x.detach().clone()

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

def bounds_vars(x,variable_bounds):

    return variable_bounds.lower - x, x - variable_bounds.upper

def rule_out_domains_cost(lower:torch.tensor,upper:torch.tensor,GUB: float,interval_cost) -> torch.tensor:

    L = create_tensor_tuple(lower,upper)
    
    costs = interval_cost(L)

    rule_outs = costs.packed()

    mask = rule_outs[:,0] <= GUB
    
    return lower[mask],upper[mask]

def feasibility_via_points(var_bounds,g,npoints = 3000000,):

    domain = var_bounds.packed()

    points = torch.rand(size = (npoints,domain.shape[0]))

    points = domain[:,0] + points*(domain[:,1] - domain[:,0])

    cst = interval_cost(points.T)

    fsb = g(points.T)

    msk = torch.all(fsb < torch.zeros((fsb.size())),dim = 0)

    pts_eval = points[msk]

    if(len(pts_eval) == 0):

        return -1

    _,ind = cst[msk].min(dim=0)

    return pts_eval[ind]

def solve_convex_program(constraints,bounds):

    rho = 1

    b = bounds.packed()

    int_midpoint = torch.mean(b,axis = 1)

    x = int_midpoint.detach().clone()

    x.requires_grad_()

    lam = torch.ones((9,))

    x_l=bounds.lower

    x_u=bounds.upper

    optimizer=LBFGSB([x],lower_bound=x_l, upper_bound=x_u, history_size=400, max_iter=500, batch_mode=True,cost_use_gradient=True)

    for ci in range(1000):

        def closure():

            optimizer.zero_grad()

            loss = .5*(torch.relu(constraints(x)) @ torch.relu(constraints(x)))


            loss.backward()

            return loss

        optimizer.step(closure)

    return x.detach().clone()

def rule_out_domains_constraints(lower:torch.tensor,upper:torch.tensor,constraints: Callable) -> torch.tensor:

    L = create_tensor_tuple(lower,upper)

    constrs = constraints(L)
    #print(-8*L[0] + L[10])
    mask = torch.ones(size = (len(lower),),dtype = bool)
    #print(constrs[3].lower > 0)
    for c in constrs:

        rule_outs = c.lower
        #print(torch.all(rule_outs > 0))
        mask = torch.where(rule_outs <= 0, mask,False)
        #print(torch.count_nonzero(mask))
    return lower[mask],upper[mask]



def sympy_grad_lambdas(expr, sym_vars,):

    grad_exprs = [sp.diff(expr, v) for v in sym_vars]

    grad_fns = [sp.lambdify(sym_vars, g, modules="torch") for g in grad_exprs]

    return grad_exprs, grad_fns

def rule_out_domains_derivatives(expr,vars,lower,upper,constraints,x,mins,maxes):

    L = create_tensor_tuple(lower,upper)
    #print((L[0]))
    _,grad_fns = sympy_grad_lambdas(expr,vars)

    mask = torch.ones((len(lower)),dtype = bool)

    for i,fn in enumerate(grad_fns):
        #print(i)
        grad = fn(*L)

        if isinstance(grad,int):

            continue

        lb = grad.lower

        ub = grad.upper

        if(torch.any(x == mins) or torch.any(x == maxes)):

            continue

        consts = constraints(L)

        for c in consts:
            #print(torch.count_nonzero(mask),lb,ub)
            #print((torch.all(c.lower < torch.zeros(len(c.lower)))))
            if(torch.all(c.lower < torch.zeros(len(c.lower)))):

                mask = torch.where(lb > 0, torch.tensor(False),mask)

                mask = torch.where(ub < 0, torch.tensor(False),mask)

    return lower[mask],upper[mask]

def bounded_vars(lower,upper,x):

    return lower + (upper - lower)*torch.sigmoid(x)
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

def main(X:IntervalTensor) -> "float":

    x1, x2, x3, x4, x5, x6, x7, x8, x9, x10, x11, x12,x13 = sp.symbols('x1 x2 x3 x4 x5 x6 x7 x8 x9 x10 x11 x12 x13', real=True)

    x = (x1, x2, x3, x4, x5, x6, x7, x8, x9, x10, x11, x12, x13)
    MF1 = (2*x1 + 50*x5/3 + x7 + 10*x9/7 + x11 + x13 + 20000)/(2*x1 + x3 + 50*x5/3 + x7 + 10*x9/7 + x11 + x13 + 20000)
    MF2 = ( 50*x5/3 + 10*x9/7 + x11 + x13 + 20000) / (50*x5/3 + x7 + 10*x9/7 + x11 + x13 + 20000)
    MF3 = (10*x9/7 + x13 + 20000)/(10*x9/7 + x11 + x13 + 20000)
    cost1 = MF1**-1.5935*185214*x1**.3322*x3**.2362*x4**.1079*5**.1616*10**-5.1 + (.2085*(.2*x2/10**3) + 2.509*(.2*x2/10**3)**.736 + .9744*(.2*x2/10**3)**-.229)*50**.93
    cost2 = MF2**-1.5935*185214*x5**.3322*x7**.2362*x8**.1079*5**.1616*10**-5.1 + ((.2085*(.2*x6/10**3) + 2.509*(.2*x6/10**3)**.736 + .9744*(.2*x6/10**3)**-.229)*50**.93)
    cost3 = MF3**-1.5935*185214*x9**.3322*x11**.2362*x12**.1079*10**-5.1 + ((.0705*(x10/10**2) - .1807*((x10/10**2)**-1.33) + 166.87*((x10/10**2)**.498))*10**-.07)
    costin = (15822*(x13*10**3)**.786)*(10**-5.1)
    costlau = 85*(3*(x3 + x7 + x11)/1000)**.460

    f = (
            cost1 + cost2 + cost3 + costin + costlau
        )

    GUB = torch.tensor([float("inf")])

    i = 0

    A,B = X.split_box_midpoint()
    mins,maxes = X.lower,X.upper
    # tl = .9*torch.tensor([1,1,1,1,1,1,1,1,1,3,3,3,1])
    # tu = torch.tensor([1,1,1,1,1,1,1,1,1,3.5,3.5,3.5,1])
    # test_interval_cost(tl,tu)
    # test_constraint_rule_out(tl,tu)
    # test_domain_derivative_rule_out(f,x,tl,tu,constraints,torch.tensor([1,1,1,1,1,1,1,1,1,3,3,3,1]),torch.tensor([0,0,0,0,0,0,0,0,0,0,0,0,0.]),torch.tensor([1.,1,1,1,1,1,1,1,1,5,5,5,1]))
    #A = A.reshape(1,13)

    #B = B.reshape(1,13)

    converged = False

    while converged != True:
        #break
        tensors = create_tensor_tuple(A,B)

        #costvec = interval_cost(tensors)

        costvec = interval_cost_2(tensors)

        lower = costvec.lower

        #if(i != 0):
            
        cost_a = interval_cost_2(A.T)

        cost_b = interval_cost_2(B.T)

        row_msk_a = torch.all(ev_x(A.T) < torch.zeros((ev_x(A.T).size())),dim = 0)

        row_msk_b = torch.all(ev_x(B.T) < torch.zeros((ev_x(B.T).size())),dim = 0)

        mask_a = cost_a[row_msk_a]
        #print(len(torch.all(ev_x(A.T) < torch.zeros((ev_x(A.T).size())),dim = 0)))
        mask_b = cost_b[row_msk_b]

        # Only update GUB when we have feasible points and the min cost improves it.
        has_b = mask_b.numel() > 0
        has_a = mask_a.numel() > 0
        #print(has_b and (torch.min(mask_b) < GUB), has_a and (torch.min(mask_a) < GUB))

        if has_b and (torch.min(mask_b) < GUB):
            GUB = torch.min(mask_b)

        if has_a and (torch.min(mask_a) < GUB):
            GUB = torch.min(mask_a)

        mask = torch.isfinite(lower)

        _,lind = lower[mask].min(dim = 0)

        index = torch.where(mask)[0][lind]

        var_bounds = IntervalTensor(A[index],B[index])
        vertices = box_vertices(A[index],B[index])
        #print(interval_cost(vertices.T), 1)
        #print(g(vertices.T))
        cost_v = interval_cost_2(vertices.T)

        row_msk_v = torch.all(ev_x(vertices.T) < torch.zeros((ev_x(vertices.T).size())),dim = 0)
        #print(torch.count_nonzero(row_msk_v))
        mask_v = cost_v[row_msk_v]
        has_v = mask_v.numel() > 0
        if has_v and (torch.min(mask_v) < GUB):
            GUB = torch.min(mask_v)
        #break
        mask = torch.ones((len(lower)),dtype = bool)
        
        mask[index] = False #This should certainly be changed later

        lower = lower[mask]

        A,B = A[mask],B[mask]

        #if i != 0:
            #feasible_points = feasibility_via_points(var_bounds,g)
        #break
        #local_min = optim_feasible(interval_cost,g,var_bounds)
        #print()
        #else:

        #local_min = feasibility_via_points(var_bounds,g)
        #local_min = solve_convex_program(ev_x,var_bounds)
        #local_min = feasibility_via_points(var_bounds,ev_x,10000000)
        local_min = optim(interval_cost_2,ev_x,var_bounds)
        if(isinstance(local_min,int)):

            print("not feasible")

            #continue

        elif torch.any(torch.tensor(ev_x(local_min)) > torch.zeros(len(ev_x(local_min)))):

            print("not feasible by optimizer")

            #continue

        else:
            if interval_cost_2(local_min) < GUB:

                GUB = interval_cost_2(local_min)
            print(GUB)
        mask = lower <= GUB
        print("GUB", GUB)
        A,B = A[mask],B[mask]

        new_A, new_B = var_bounds.split_box_midpoint()

        #newcosts = interval_cost(create_tensor_tuple(new_A,new_B))

        #mask = newcosts.lower <= GUB

        #new_A,new_B = new_A[mask],new_B[mask]

        dL,dH = rule_out_domains_cost(new_A,new_B,GUB,interval_cost_2)
        print(len(dL))
        dL2,dH2 = rule_out_domains_constraints(dL,dH,g2_v)
        print(len(dL2))
        dlf,dhf = rule_out_domains_derivatives(f,(x),dL2,dH2,g2_v,local_min,mins,maxes)
        print(len(dlf))
        #print(len(dlf))
        A = torch.vstack((A,dlf))

        B = torch.vstack((B,dhf))
        print(len(A),len(B))
        # if i == 255:
        #     print("=== ITERATION 255 SNAPSHOT ===")
        #     print("GUB:", GUB)
        #     print("A,B shapes:", A.shape, B.shape)
        #     print("domain_diameter:", domain_diameter(A, B))
        #     print("lower min/max:", lower.min().item(), lower.max().item())
        #     print("num remaining domains:", A.shape[0])
        #     print("==============================")
        #     return A, B
        print(f"iteration {i} complete", domain_diameter(A,B))

        i+= 1

        converged = convergence_criterion(A,B,-1e-5)

        if converged:

            return A,B
        
        # minis = torch.min(A,0)[0]

        # maxis = torch.max(B,0)[0]

        # lengths = maxis-minis

        # if(lengths[0] < 1):

        #     print("This iteration")

def test_interval_cost(lower,upper,):
    lower = lower.reshape(1,13)
    upper = upper.reshape(1,13)
    L = create_tensor_tuple(lower,upper)
    costvec = interval_cost(L)
    #print(costvec)
    assert costvec.lower < 0
def test_constraint_rule_out(lower,upper):
    lower = lower.reshape(1,13)
    upper = upper.reshape(1,13)
    x,y = rule_out_domains_constraints(lower,upper,constraints)
    #print(x,y)
    assert len(x) > 0
    assert len(y) > 0
def test_domain_derivative_rule_out(expr,vars,lower,upper,constraints,x,mins,maxes):
    lower = lower.reshape(1,13)
    upper = upper.reshape(1,13)
    x1,y = rule_out_domains_derivatives(expr,vars,lower,upper,constraints,x,mins,maxes)
    #print(x1,y)
    assert len(x1) > 0
    assert len(y) > 0

if __name__ == "__main__":

    s = 13

    #X = IntervalTensor(torch.tensor([0,0,0,0,0,0,0,0,0,2,2,2,0.]),torch.tensor([1.,1,1,1,1,1,1,1,1,5,5,5,1]))

    #print(interval_cost(torch.tensor([1,1,1,1,1,1,1,1,1,3,3,3,1])))

    #print(constraints(torch.tensor([1,1,1,1,1,1,1,1,1,3,3,3,1])))

    X = IntervalTensor(torch.tensor([100.,4700,3000.,125,10,365,300,75,5,50,50,50,2.5]),torch.tensor([120,4900.,3500,150,100,370,380,100,50,200,200,70,4]))
    pt = torch.tensor([100.001,4715.25,3000.02,125.002,10.0028,370,300.005,75.0046,5.00138,50.0046,50.0046,50.0074,2.50005])
    print(interval_cost_2(pt))
    print(g2_v(pt))
    #print(X)
    A,B = main(X = X)
    #point = torch.tensor([.3,.5,.6])
    #main(X = X)    # print(interval_cost(x1,x2))
    # print(constraints(1.,2.))
    # return_min_and_max(interval_cost,constraints,bounds)
    # print(interval_cost(0,0))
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
#     #print(len(constraints(*init_guess)))
#     while it < nits:
       
#         L = f(x) + lam @ g(x)
#         grad_x = torch.autograd.grad(L, x, create_graph=True)[0]
#         H = torch.autograd.functional.hessian(lambda x_: f(x_) + lam @ g(x_), x)
#         J = torch.autograd.functional.jacobian(g, x)
#         #print(H,J)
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
#         #print(g(new_x))
#         # while not torch.all(g(new_x) <= 0.):
#         #     alpha *= .8
#         #     print(g(new_x))
#         #     new_x = x + alpha*dx
#         for i in range(5):
#             #print( dx*alpha )
#             if torch.all(g(new_x) <= 0.):
#                 break
#             else:
#                 alpha *= .8
                
#                 new_x = x + alpha*dx
#         #break
#         x = new_x

#         lam = lam + dlam
#         it += 1
#         #print(g(x))
#         #print(x + dx)
#         #print(lam + dlam)
#         #if eps < tol:

#             #print("Converged!", x, lam)
#     return x
