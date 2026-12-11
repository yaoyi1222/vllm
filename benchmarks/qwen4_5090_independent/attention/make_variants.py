"""Create isolated Triton modules for a paired microbenchmark from stock source."""

import argparse
from pathlib import Path


def replace(source, old, new):
    if source.count(old) != 1:
        raise ValueError(f"Unexpected source near {old[:70]!r}")
    return source.replace(old, new)


def transpose(source, *, qk, pv):
    if qk:
        source = replace(
            source,
            "        scores = tl.dot(query_even, key_even.T) + tl.dot(query_odd, key_odd.T)",
            """        if BLOCK_M == 8 and BLOCK_N == 32:
            scores = (tl.dot(key_even, query_even.T) + tl.dot(key_odd, query_odd.T)).T
        else:
            scores = tl.dot(query_even, key_even.T) + tl.dot(query_odd, key_odd.T)""",
        )
    if pv:
        original = """        acc_even = tl.dot(probabilities_fp16, value_even, acc=acc_even * alpha[:, None])
        acc_odd = tl.dot(probabilities_fp16, value_odd, acc=acc_odd * alpha[:, None])"""
        source = replace(
            source,
            original,
            """        if BLOCK_M == 8 and BLOCK_N == 32:
            acc_even = tl.dot(value_even.T, probabilities_fp16.T,
                              acc=(acc_even * alpha[:, None]).T).T
            acc_odd = tl.dot(value_odd.T, probabilities_fp16.T,
                             acc=(acc_odd * alpha[:, None]).T).T
        else:
"""
            + "\n".join("    " + line for line in original.splitlines()),
        )
    return source


def compressed_page_offsets(source):
    start = source.index("        selected_token = qsa_selected_tokens(")
    end = source.index("        key_even, key_odd =", start)
    original = source[start:end]
    grouped = """        if (BLOCK_N % COMPRESS_RATIO == 0 and
            PAGE_SIZE % COMPRESS_RATIO == 0 and
            COMPRESS_RATIO & (COMPRESS_RATIO - 1) == 0):
            # All tokens in each aligned selection group share a physical page.
            group = tile * (BLOCK_N // COMPRESS_RATIO) + tl.arange(
                0, BLOCK_N // COMPRESS_RATIO
            )
            seq_len = tl.maximum(position.to(tl.int32) + 1, 0)
            completed = seq_len // COMPRESS_RATIO
            expanded = tl.minimum(completed, BLOCK_TOPK)
            in_list = group < expanded
            block = tl.load(
                block_ids_ptr + row * stride_block_ids_row + group,
                mask=in_list, other=-1,
            )
            open_group = (group == expanded) & (seq_len % COMPRESS_RATIO != 0)
            block = tl.where(open_group, completed, block)
            safe_block = tl.maximum(block, 0)
            page = safe_block // (PAGE_SIZE // COMPRESS_RATIO)
            valid_group = ((request >= 0) & (request < num_requests)
                           & (block >= 0) & (page < PAGE_TABLE_WIDTH))
            physical_page = tl.load(
                block_table_ptr + safe_request * stride_table_req + page,
                mask=valid_group, other=-1,
            )
            valid_group &= (physical_page >= 0) & (physical_page < num_cache_blocks)
            base = (tl.maximum(physical_page, 0).to(tl.int64) * stride_kv_block
                    + safe_block % (PAGE_SIZE // COMPRESS_RATIO)
                    * COMPRESS_RATIO * stride_kv_token)
            within = tl.arange(0, COMPRESS_RATIO)
            token_offset = tl.reshape(base[:, None] + within[None, :] * stride_kv_token,
                                      (BLOCK_N,))
            valid = tl.reshape(valid_group[:, None] & (
                in_list[:, None] | (within[None, :] < seq_len % COMPRESS_RATIO)
            ), (BLOCK_N,))
        else:
"""
    source = (
        source[:start]
        + grouped
        + "".join(
            "    " + line if line.strip() else line
            for line in original.splitlines(True)
        )
        + source[end:]
    )
    return source


def dense_dims(s):
    start = s.index("    return tl.inline_asm_elementwise(")
    end = s.index("\n\n@triton.jit", start)
    s = (
        s[:start]
        + '''    words = tl.inline_asm_elementwise(
        asm="""
        {
        .reg .b8 b0, b1, b2, b3;
        mov.b32 {b0, b1, b2, b3}, $4;
        cvt.rn.f16x2.e2m1x2 $0, b0;
        cvt.rn.f16x2.e2m1x2 $1, b1;
        cvt.rn.f16x2.e2m1x2 $2, b2;
        cvt.rn.f16x2.e2m1x2 $3, b3;
        }
        """,
        constraints="=r,=r,=r,=r,r",
        args=[packed], dtype=tl.uint32, is_pure=True, pack=4,
    )
    even = words.to(tl.uint16).to(tl.float16, bitcast=True)
    odd = (words >> 16).to(tl.uint16).to(tl.float16, bitcast=True)
    return tl.reshape(tl.join(even, odd), (packed.shape[0], 2 * packed.shape[1]))
'''
        + s[end:]
    )
    s = replace(
        s, "(rows.shape[0], HEAD_DIM // 16, 8)", "(rows.shape[0], HEAD_DIM // 16, 16)"
    )
    s = replace(
        s,
        "\n        (rows.shape[0], HEAD_DIM // 2),",
        "\n        (rows.shape[0], HEAD_DIM),",
    )
    s = replace(
        s,
        "    even, odd = _e2m1_to_fp16(packed)\n    return even * scales, odd * scales",
        "    return _e2m1_to_fp16(packed) * scales",
    )
    s = replace(
        s,
        "    pair_offsets = tl.arange(0, HALF)",
        "    dim_offsets = tl.arange(0, HEAD_DIM)",
    )
    s = replace(
        s, "        + 2 * pair_offsets[None, :]", "        + dim_offsets[None, :]"
    )
    s = replace(
        s,
        "    query_even = tl.load(q_even_ptrs, mask=head_mask, other=0.0).to(tl.float16)\n"
        "    query_odd = tl.load(q_even_ptrs + 1, mask=head_mask, other=0.0).to(tl.float16)",
        "    query = tl.load(q_even_ptrs, mask=head_mask, other=0.0).to(tl.float16)",
    )
    s = replace(
        s,
        "    acc_even = tl.zeros((BLOCK_M, HALF), dtype=tl.float32)\n"
        "    acc_odd = tl.zeros((BLOCK_M, HALF), dtype=tl.float32)",
        "    acc = tl.zeros((BLOCK_M, HEAD_DIM), dtype=tl.float32)",
    )
    s = replace(
        s, "        key_even, key_odd = _load_qat_rows", "        key = _load_qat_rows"
    )
    s = replace(
        s,
        "        value_even, value_odd = _load_qat_rows",
        "        value = _load_qat_rows",
    )
    s = replace(
        s,
        "        scores = tl.dot(query_even, key_even.T) + tl.dot(query_odd, key_odd.T)",
        "        scores = tl.dot(query, key.T)",
    )
    s = replace(
        s,
        "        acc_even = tl.dot(probabilities_fp16, value_even, acc=acc_even * alpha[:, None])\n"
        "        acc_odd = tl.dot(probabilities_fp16, value_odd, acc=acc_odd * alpha[:, None])",
        "        acc = tl.dot(probabilities_fp16, value, acc=acc * alpha[:, None])",
    )
    start = s.index("    output_even = tl.where(")
    end = s.index("        output_gate = tl.load(", start)
    s = (
        s[:start]
        + """    output_values = tl.where(has_values[:, None], acc * inv_normalizer[:, None], 0.0)
    if NUM_SPLITS == 1:
        normalized_output = output_values.to(output_ptr.dtype.element_ty)
"""
        + s[end:]
    )
    s = replace(
        s,
        "tl.reshape(tl.join(output_even, output_odd), (BLOCK_M, HEAD_DIM))",
        "output_values",
    )
    return s


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("dest", type=Path)
    args = parser.parse_args()
    source = args.source.read_text()
    args.dest.mkdir(parents=True, exist_ok=True)
    for name, contents in {
        "stock": source,
        "qk": transpose(source, qk=True, pv=False),
        "pv": transpose(source, qk=False, pv=True),
        "both": transpose(source, qk=True, pv=True),
        "group": compressed_page_offsets(source),
        "dense": dense_dims(source),
    }.items():
        (args.dest / f"qsa_{name}.py").write_text(contents)


if __name__ == "__main__":
    main()
