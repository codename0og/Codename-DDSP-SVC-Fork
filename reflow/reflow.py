import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from tqdm import tqdm


class RectifiedFlow(nn.Module):
    def __init__(self, 
                velocity_fn, 
                out_dims=128,
                spec_min=-12, 
                spec_max=2):
        super().__init__()
        self.velocity_fn = velocity_fn
        self.out_dims = out_dims
        self.spec_min = spec_min
        self.spec_max = spec_max
    
    def reflow_loss(self, x_1, t, cond, loss_type='l2_lognorm', generator=None, return_state=False):
        if generator is None:
            x_0 = torch.randn_like(x_1)
        else:
            x_0 = torch.randn(x_1.shape, device=x_1.device, dtype=x_1.dtype, generator=generator)
        v_target = x_1 - x_0
        x_t = x_0 + t[:, None, None, None] * v_target
        v_pred = self.velocity_fn(x_t, 1000 * t, cond)
        
        if loss_type == 'l1':
            loss = (v_target - v_pred).abs().mean()
        elif loss_type == 'l2':
            loss = F.mse_loss(v_target, v_pred)
        elif loss_type == 'l2_lognorm':
            weights = 0.398942 / t / (1 - t) * torch.exp(-0.5 * torch.log(t / ( 1 - t)) ** 2)
            loss = torch.mean(weights[:, None, None, None] * F.mse_loss(v_target, v_pred, reduction='none'))
        else:
            raise NotImplementedError()

        if return_state:
            state = {
                'v_pred': v_pred,
                'x_t': x_t.detach(),
                't': t.detach(),
                'cond': cond.detach(),
                'v_target': v_target.detach(),
            }
            return loss, state
        return loss
    
    def sample_euler(self, x, t, dt, cond):
        x += self.velocity_fn(x, 1000 * t, cond) * dt
        t += dt
        return x, t
        
    def sample_rk4(self, x, t, dt ,cond):
        k_1 = self.velocity_fn(x, 1000 * t, cond)
        k_2 = self.velocity_fn(x + 0.5 * k_1 * dt, 1000 * (t + 0.5 * dt), cond)
        k_3 = self.velocity_fn(x + 0.5 * k_2 * dt, 1000 * (t + 0.5 * dt), cond)
        k_4 = self.velocity_fn(x + k_3 * dt, 1000 * (t + dt), cond)
        x += (k_1 + 2 * k_2 + 2 * k_3 + k_4) * dt / 6
        t += dt
        return x, t

    def sample_dopri5(self, x, cond, t0, t1, initial_step, rtol=1e-3, atol=1e-5, max_nfe=1000, use_tqdm=True):
        if rtol <= 0 or atol <= 0:
            raise ValueError("DOPRI5 tolerances must be positive")
        if max_nfe < 7:
            raise ValueError("DOPRI5 max_nfe must be at least 7")

        batch = x.shape[0]
        device = x.device

        t = float(t0)
        t1 = float(t1)
        span = t1 - t

        if span <= 0:
            return x, 0, 0, 0

        h = min(float(initial_step), span)
        min_h = max(1e-8, span * 1e-7)

        def evaluate(state, time_value):
            tt = torch.full(
                (batch,),
                time_value,
                device=device,
                dtype=torch.float32
            )
            return self.velocity_fn(state, 1000.0 * tt, cond)

        nfev = 1
        accepted = 0
        rejected = 0

        # First-stage evaluation
        k1 = evaluate(x, t)

        pbar = (tqdm(total=span, desc="DOPRI5 integration", unit="time") if use_tqdm else None)

        try:
            while t < t1:
                if nfev + 6 > max_nfe:
                    raise RuntimeError(
                        f"DOPRI5 reached max_nfe={max_nfe} "
                        f"before finishing integration. "
                        f"Accepted={accepted}, rejected={rejected}"
                    )

                remaining = t1 - t
                h = min(h, remaining)
                final_step = h >= remaining

                # Dormand-Prince 5(4) stages
                k2 = evaluate(x + h * (1/5) * k1, t + h * (1/5))

                k3 = evaluate(x + h * ((3/40) * k1 + (9/40) * k2), t + h * (3/10))

                k4 = evaluate(x + h * ((44/45) * k1 - (56/15) * k2 + (32/9) * k3), t + h * (4/5))

                k5 = evaluate(x + h * ((19372/6561) * k1 - (25360/2187) * k2 + (64448/6561) * k3 - (212/729) * k4), t + h * (8/9))

                k6 = evaluate(x + h * ((9017/3168) * k1 - (355/33) * k2 + (46732/5247) * k3 + (49/176) * k4 - (5103/18656) * k5), t + h)

                # Fifth-order solution
                y5 = x + h * ((35/384) * k1 + (500/1113) * k3 + (125/192) * k4 - (2187/6784) * k5 + (11/84) * k6)

                # Seventh stage (also FSAL for next accepted step)
                k7 = evaluate(y5, t + h)

                # Embedded fourth-order solution
                y4 = x + h * ((5179/57600) * k1 + (7571/16695) * k3 + (393/640) * k4 - (92097/339200) * k5 + (187/2100) * k6 + (1/40) * k7)

                nfev += 6

                # Estimate local error in FP32
                error = (y5 - y4).float()
                scale = (atol + rtol * torch.maximum(x.float().abs(), y5.float().abs()))
                error_norm = torch.sqrt(torch.mean((error / scale).square())).item()

                if not np.isfinite(error_norm):
                    raise RuntimeError("DOPRI5 encountered a non-finite error estimate")

                # Accept or reject the proposed step
                if error_norm <= 1.0:
                    x = y5
                    t = t1 if final_step else t + h

                    # FSAL: reuse the last evaluation
                    k1 = k7
                    accepted += 1

                    if pbar is not None:
                        pbar.update(h)
                else:
                    rejected += 1

                if t >= t1:
                    break

                # Adaptive step-size controller
                if error_norm == 0:
                    factor = 5.0
                else:
                    factor = 0.9 * error_norm ** (-0.2)

                factor = min(5.0, max(0.2, factor))

                if error_norm > 1.0:
                    factor = min(1.0, factor)

                h *= factor

                if h < min_h:
                    raise RuntimeError(
                        "DOPRI5 step size became too small. "
                        "Check tolerances and numerical precision."
                    )

        finally:
            if pbar is not None:
                pbar.close()

        return x, nfev, accepted, rejected

    def forward(self, 
                condition, 
                gt_spec=None, 
                infer=True,
                infer_step=10,
                method='euler',
                t_start=0.0,
                use_tqdm=True,
                generator=None,
                rtol=1e-3,
                atol=1e-5,
                max_nfe=2000,
                return_state=False):
        cond = condition.transpose(1, 2) # [B, H, T]
        b, device = condition.shape[0], condition.device
        if t_start < 0.0:
            t_start = 0.0
        if not infer:
            x_1 = self.norm_spec(gt_spec)
            x_1 = x_1.transpose(1, 2)[:, None, :, :]  # [B, 1, M, T]
            t = t_start + (1.0 - t_start) * torch.rand(b, device=device, generator=generator)
            t = torch.clip(t, 1e-7, 1-1e-7)
            return self.reflow_loss(
                x_1, t, cond=cond, generator=generator, return_state=return_state)
        else:
            shape = (cond.shape[0], 1, self.out_dims, cond.shape[2]) # [B, 1, M, T]
            
            # initial condition and step size of the ODE
            if gt_spec is None:
                x = torch.randn(shape, device=device, generator=generator)
                t = torch.full((b,), 0.0, device=device, dtype=torch.float32)
                dt = 1.0 / infer_step
            else:
                norm_spec = self.norm_spec(gt_spec)
                norm_spec = norm_spec.transpose(1, 2)[:, None, :, :] # [B, 1, M, T]
                x = t_start * norm_spec + (1 - t_start) * torch.randn(shape, device=device, generator=generator)
                t = torch.full((b,), t_start, device=device, dtype=torch.float32)
                dt = (1.0 - t_start) / infer_step 
                  
            if method == 'euler':
                if use_tqdm:
                    for i in tqdm(range(infer_step), desc='sample time step', total=infer_step):
                        x, t = self.sample_euler(x, t, dt, cond)
                else:
                    for i in range(infer_step):
                        x, t = self.sample_euler(x, t, dt, cond)
            
            elif method == 'rk4':
                if use_tqdm:
                    for i in tqdm(range(infer_step), desc='sample time step', total=infer_step):
                        x, t = self.sample_rk4(x, t, dt, cond)
                else:
                    for i in range(infer_step):
                        x, t = self.sample_rk4(x, t, dt, cond)

            elif method.lower() == 'dopri5':
                ode_t0 = 0.0 if gt_spec is None else float(t_start)
                x, nfev, accepted, rejected = self.sample_dopri5(
                    x,
                    cond,
                    ode_t0,
                    1.0,
                    initial_step=(1.0 - ode_t0) / infer_step,
                    rtol=rtol,
                    atol=atol,
                    max_nfe=max_nfe,
                    use_tqdm=use_tqdm
                )
                print(
                    f"DOPRI5 | NFE: {nfev} | "
                    f"Accepted: {accepted} | "
                    f"Rejected: {rejected}"
                )

            else:
                raise NotImplementedError(method)
                
            x = x.squeeze(1).transpose(1, 2)  # [B, T, M]
            
            return self.denorm_spec(x)

    def norm_spec(self, x):
        return (x - self.spec_min) / (self.spec_max - self.spec_min) * 2 - 1

    def denorm_spec(self, x):
        return (x + 1) / 2 * (self.spec_max - self.spec_min) + self.spec_min
