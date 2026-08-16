"""
16C — Multi-Query Attention (MQA) implementation from first principles.
"""

import numpy as np
from nysi.nn.attention_config import AttentionConfig
from nysi.nn.gqa import GroupedQueryAttention


class MultiQueryAttention(GroupedQueryAttention):
    """
    Multi-Query Attention (MQA; Shazeer, 2019):
    Special case of Grouped-Query Attention where num_kv_heads = 1.
    All query heads share a single Key head and single Value head.
    """

    def __init__(
        self,
        d_model: int,
        num_query_heads: int,
        causal: bool = True,
        use_rope: bool = False,
        seed: int | None = None,
    ) -> None:
        cfg = AttentionConfig(
            d_model=d_model,
            num_query_heads=num_query_heads,
            num_kv_heads=1,  # Single shared KV head
            causal=causal,
            use_rope=use_rope,
        )
        super().__init__(config=cfg, seed=seed)
