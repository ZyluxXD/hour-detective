import sdm.nn.attention as attention
from torch import device as torch_device
import functools
import sdm.models.tabfm.cell_embedding as cell_embedding


def apply(budget_mb: int) -> None:
    # convert mb to bytes
    budget_bytes = int(budget_mb * 1024 * 1024)

    # override auto_batch_size_limit in sdm.nn.attention.TransformerBlock
    # lower the batch size memory limit
    def override_auto_batch_size_limit(
            self,
            device: torch_device,
            element_size: int,
            query_length: int,
            key_value_length: int | None = None,
    ) -> int:
        bytes_per_example = self.peak_bytes_per_example(
            element_size=element_size,
            query_length=query_length,
            key_value_length=key_value_length,
        )
        limit = budget_bytes // max(bytes_per_example, 1)
        return min(max(limit, 1), 65_535)

    attention.TransformerBlock.auto_batch_size_limit = override_auto_batch_size_limit

    # override sdm.models.tabfm.cell_embedding.CellEmbedding.forward
    current = cell_embedding.CellEmbedding.forward
    original_forward = getattr(current, "__wrapped__", current)

    @functools.wraps(original_forward)
    def wrapped_forward(
            self,
            x,
            categorical_mask,
            *,
            num_columns=None,
            batch_size_limit=None,
            out=None,
            **kwargs,
    ):
        if batch_size_limit == "auto" and x.device.type != "cuda" and batch_size_limit is not None:
            element_size = x.element_size()
            bytes_per_example = (
                    2 * self.group_size * self.num_frequencies * element_size
                    + 2 * self.channels * element_size
            )
            batch_size_limit = budget_bytes // max(bytes_per_example, 1)
            batch_size_limit = max(batch_size_limit, 1)
        return original_forward(
            self,
            x,
            categorical_mask,
            num_columns=num_columns,
            batch_size_limit=batch_size_limit,
            out=out,
            **kwargs,
        )

    wrapped_forward.__wrapped__ = original_forward
    cell_embedding.CellEmbedding.forward = wrapped_forward
