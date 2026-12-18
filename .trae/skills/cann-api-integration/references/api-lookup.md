# CANN API 查找表与文档索引

## c_api 头文件分类（`C:\project\CANN\asc-devkit\include\c_api`）

| 目录 | 用途 | 代表头文件 |
|---|---|---|
| `reg_compute/compute/` | 寄存器级向量计算（SIMD 核心） | `reg_arith.h` `reg_broadcast.h` `reg_compare.h` `reg_convert.h` `reg_logic.h` `reg_mask.h` `reg_reduce.h` `reg_permute_sel.h` `reg_gather.h` `reg_histogram.h` `reg_index.h` `reg_fused.h` |
| `reg_compute/load/` `store/` | 寄存器与 UB 之间的对齐/非对齐搬运 | `loadalign.h` `loadunalign.h` `storealign.h` `storeunalign.h` |
| `reg_compute/` | 寄存器搬运/同步/向量入口 | `reg_load.h` `reg_store.h` `reg_copy.h` `reg_sync.h` `reg_convert.h` `reg_vector.h` |
| `vector_compute/compute/` | 向量级（非寄存器）计算 | `vector_arith.h` `vector_broadcast.h` `vector_compare.h` `vector_sort.h` 等 |
| `scalar_compute/` | 标量计算 | `scalar_bit.h` `scalar_convert.h` `scalar_load.h` `scalar_store.h` |
| `cube_compute/` `cube_datamove/` | Cube 单元 | `cube_compute.h` `cube_datamove.h` |
| `atomic/` `sync/` `cache_ctrl/` `misc/` | 原子/同步/缓存/杂项 | `atomic.h` `sync.h` `cache_ctrl.h` `misc.h` |
| `defs/` | 类型、枚举、常量、宏 | `type.h` `enum.h` `constant.h` `macro.h` |

入口聚合头：`include/c_api/asc_simd.h`、`asc_reg_vector.h`、`asc_memory_vector.h`、`asc_cube.h`。

## 文档索引（`C:\project\CANN\asc-devkit\docs\zh\api\SIMD-API\c_api`）

- 每个 API 一个 md，路径与头文件分类大致对应，例如：
  `docs/zh/api/SIMD-API/c_api/reg_compute/reg_broadcast/asc_duplicate_scalar.md`
- 每类有汇总页：`<category>/overview.md`、`<category>/<category>.md`
- 全局清单：`docs/zh/api/api_list.md`、`docs/zh/api/SIMD-API/c_api/README.md`、`docs/zh/api/SIMD-API/c_api/c_api.md`
- 已废弃接口单列：`c_api/deprecated_interface/*_deprecated.md`（新增绑定时避开）
- 边界值/精度/性能附录：`docs/zh/api/appendix/*.md`

检索建议：用文件名（API 名）直接 Glob，例如 `**/asc_duplicate_scalar.md`；用 Grep 在全文档目录里搜 API 名定位它属于哪一类。

## 类型名对照

| 语义 | TileLang 别名（`src/tl_templates/ascend/ascend_fp8.h`） | CANN / CCE 内建 | 文档名 |
|---|---|---|---|
| fp8 e4m3 | `fp8_e4_t` | `float8_e4m3_t` | `fp8_e4m3fn_t` |
| fp8 e5m2 | `fp8_e5_t` | `float8_e5m2_t` | `fp8_e5m2_t` |
| fp8 字节 | `fp8_e8_t` | `uint8_t` | — |

`fp8_e4m3fn_t` 与 `float8_e4m3_t` 是同一类型的两个名字（CANN 侧 `impl/utils/common_types.h` 用 `using` 等价），所以"名字对不上"通常不是原因。

## 验证命令模板

```text
# 源码级断言（不需要真正跑设备，但仍需可用 tilelang 构建）
python -m pytest testing/ascend/language/simdvf/<file>.py -k "<test_name>" -v

# 设备级（必须在 NPU 主机上）
pytest testing/ascend/language/simdvf/<file>.py -k "<test_name>" -v
```

对照范式：`testing/ascend/language/simdvf/test_simdvf_vdup_broadcast.py`（int8 vs fp8 广播隔离对比）、`test_simdvf_fill.py`（fill 的零/非零数值验证）。
