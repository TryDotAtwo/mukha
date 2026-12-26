"""Conservative int32 geometry checks before conversion or GPU allocation.

These checks do not establish that the device or host has enough memory.
"""
INT32_MAX = (1 << 31) - 1


def validate_capacity(*, n, forest, local, slots, edges, max_col):
    values = (n, forest, local, slots, edges, max_col)
    if any(type(x) is not int for x in values):
        raise ValueError('Geometry dimensions must be Python integers')
    if not (1 <= n <= 200000 and 1 <= forest <= 200000 and 1 <= local <= 1000000 and
            2 <= slots <= INT32_MAX and 1 <= edges <= INT32_MAX and 0 <= max_col < n):
        raise ValueError('Geometry outside component limits')
    if slots * n > INT32_MAX:
        raise ValueError('Point queue indexing exceeds signed int32')
    if slots * local > INT32_MAX:
        raise ValueError('Local queue indexing exceeds signed int32')
