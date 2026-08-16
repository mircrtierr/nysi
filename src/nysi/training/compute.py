"""
Compute Estimator calculating theoretical training FLOPs, forward/backward operations, and memory footprints.
"""

from dataclasses import dataclass


@dataclass
class ComputeEstimate:
    """Theoretical training compute and memory footprint estimates."""

    parameter_count: int
    total_tokens: int
    forward_flops_per_token: float
    backward_flops_per_token: float
    total_flops_per_token: float
    total_training_flops: float
    total_gigaflops: float
    total_teraflops: float
    estimated_param_memory_bytes: int
    estimated_optimizer_memory_bytes: int
    estimated_total_memory_bytes: int
    estimated_total_memory_mb: float


class ComputeEstimator:
    """
    Theoretical Compute & Memory Estimator for Transformer model pretraining.
    Calculations are theoretical estimates based on standard FLOP formulations (6 * Params * Tokens).
    """

    @staticmethod
    def estimate(
        parameter_count: int,
        total_tokens: int,
        bytes_per_param: int = 8,  # 64-bit float
    ) -> ComputeEstimate:
        """
        Estimates total training FLOPs and memory footprint.
        Forward FLOPs/token ~ 2 * Params
        Backward FLOPs/token ~ 4 * Params
        Total FLOPs/token ~ 6 * Params
        Total Training FLOPs = 6 * Params * Tokens
        """
        fwd_flops_tok = 2.0 * parameter_count
        bwd_flops_tok = 4.0 * parameter_count
        total_flops_tok = 6.0 * parameter_count

        total_flops = total_flops_tok * total_tokens
        gflops = total_flops / 1e9
        tflops = total_flops / 1e12

        param_mem = parameter_count * bytes_per_param
        # AdamW maintains first and second momentum vectors (2 * bytes_per_param)
        opt_mem = parameter_count * (2 * bytes_per_param) + (parameter_count * bytes_per_param)  # m + v + grad
        total_mem = param_mem + opt_mem
        total_mem_mb = total_mem / (1024.0 * 1024.0)

        return ComputeEstimate(
            parameter_count=parameter_count,
            total_tokens=total_tokens,
            forward_flops_per_token=fwd_flops_tok,
            backward_flops_per_token=bwd_flops_tok,
            total_flops_per_token=total_flops_tok,
            total_training_flops=total_flops,
            total_gigaflops=gflops,
            total_teraflops=tflops,
            estimated_param_memory_bytes=param_mem,
            estimated_optimizer_memory_bytes=opt_mem,
            estimated_total_memory_bytes=total_mem,
            estimated_total_memory_mb=total_mem_mb,
        )
