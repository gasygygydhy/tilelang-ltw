---
name: cann-api-integration
description: Bind and verify CANN device APIs in the TileLang Ascend backend. Use when adding or debugging a T.simd or T.vmi intrinsic, editing a simd_inst wrapper, or checking CANN op or dtype support. Do not use for non-Ascend backends.
---

# CANN API 集成与验证（TileLang Ascend 后端）

在 TileLang Ascend 后端里新增、调试、验证一个 CANN device API 绑定时，按下面的分层和验证方法来。

## 本地资料位置

- CANN 开发包源码（已下载）：`C:\project\CANN\asc-devkit`
  - c_api 头文件：`include/c_api/**`（如 `reg_compute/compute/reg_broadcast.h`）
  - 中文文档：`docs/zh/api/SIMD-API/c_api/**`
  - 线上文档：`https://gitcode.com/cann/asc-devkit/tree/9.3.0/docs/zh/api`
- TileLang 侧：
  - C++ 模板包装层：`src/tl_templates/ascend/simd_inst.h`（`simd_inst::*`），还有 `ascend_fp8.h`、`common.h`
  - 设备 codegen：`src/ascend/codegen/codegen_ascend.cc`
  - 降级 pass：`src/ascend/transform/*.cc`
  - Python DSL：`tilelang/ascend/language/simd.py`（`T.simd.*`）、必要时 `vmi.py`
  - 测试：`testing/ascend/language/simdvf/`

## 分层模型（从下到上）

1. **CANN c_api（官方，不改）**：`asc_duplicate_scalar`、`asc_add`、`asc_copy_*` 等，签名与 dtype 支持以头文件为准。
2. **TileLang 模板层**：`simd_inst::vdup` 这类薄包装，函数体内直接调用 CANN 内建，并把"CANN 出参风格"转成"返回值风格 `vec_t<T>`"。
3. **Codegen**：在 [codegen_ascend.cc](file:///c:/project/tilelang-ltw/src/ascend/codegen/codegen_ascend.cc) 发射 `simd_inst::<op><类型>(...)`，类型名由 `PrintType` 决定。
4. **Lowering**：在 `src/ascend/transform/*.cc` 决定操作的寄存器 dtype、mask、向量长度等。
5. **Python DSL**：`T.simd.*` 里做 dtype 字符串校验、lane 数换算、mask 默认值。

`simd_inst::vdup` 不是 CANN API，是 TileLang 包装；它内部调用的 `asc_duplicate_scalar` 才是 CANN API。改绑定时先分清你要动的是哪一层。

## 查一个 CANN API（三步）

1. **文档**：`docs/zh/api/SIMD-API/c_api/<category>/<name>.md`。看参数、返回值、`<dtype>` 占位符集合、支持的架构（如 `dav-3510`）。
2. **头文件**：`include/c_api/**/<name>.h`。看真实重载（可能是 `void f(vector_T& dst, T v, vector_bool mask)` 与 `vector_T f(T v, vector_bool mask)` 两个版本），确认 dtype 集合是否真被声明。
3. **类型别名**：确认 dtype 名字对应哪个 CCE 内建。例：CANN 文档 `fp8_e4m3fn_t == float8_e4m3_t`，TileLang `fp8_e4_t = float8_e4m3_t` —— 同一个 CCE 内建类型，不是别名写错。

## 写一个绑定（步骤）

1. 在 [simd_inst.h](file:///c:/project/tilelang-ltw/src/tl_templates/ascend/simd_inst.h) 加模板包装（返回 `vec_t<T>`，内部调 CANN 内建）。
2. 在 [codegen_ascend.cc](file:///c:/project/tilelang-ltw/src/ascend/codegen/codegen_ascend.cc) 加发射分支（`simd_inst::<op><` + `PrintType(...)`）。
3. 在 [simd.py](file:///c:/project/tilelang-ltw/tilelang/ascend/language/simd.py) 加 `T.simd.<op>`（dtype 校验 + lane 数 + 默认 mask）。
4. 若需要新的寄存器 dtype / mask 决策，改对应 lowering pass（`src/ascend/transform/`）。
5. 加测试（见下）。

## 验证（最关键）

两种测试必须都覆盖，**不能只用一种**：

- **源码级（lower-only）**：`tilelang.lower(fn, target="ascend").kernel_source`，断言生成的 CCE 源串。
  只做 TIR 降级 + 源码生成，**不调用 bisheng**。它只能证明"发射的代码是我们要的"，**不能证明 CANN 后端能编译/支持**。
- **设备级**：`tilelang.compile(fn, target="ascend", out_idx=-1)` → 运行 → 比对返回值。
  会走 `bisheng.compile_ascend`，**唯一**能确认 CANN 包真的能编译并跑对的方式。

判定规则：

- lower 测试通过 ≠ 设备支持，它只是字符串断言。
- 只有设备测试通过，才能下结论"CANN 支持该 op/dtype（本机这台设备上）"。
- 崩溃发生在设备编译阶段时，lower 测试会**照常通过**，别被误导。

### 读 bisheng 崩溃

报错里通常含 `Command:` 和 `Source:` 两段。读 `Source:` 里那一行 CCE 代码——那就是崩溃的输入。若 stack 出现 `Per-file LLVM IR generation` / `Generating code for declaration ...` / `Segmentation fault`，说明是 bisheng 后端代码生成 bug，不是你写错接口或类型。

### 本机限制

开发机是 Windows、无 NPU，`import tilelang` 可能失败。本机只能做 `python -m py_compile` 之类的静态检查；**设备级测试必须在 NPU 主机（Linux）上跑**，参考环境：`/home/ltw/pl6/tilelang-ltw`，CANN 在 `/home/CANN/...`。

## 已知坑

- **文档声称支持 ≠ 后端可用**。CANN 9.3.0 weekly 文档列 `asc_duplicate_scalar` 支持 `fp8_e5m2_t` / `fp8_e4m3fn_t`，但 bisheng 对 `simd_inst::vdup<fp8_e4_t>(fp8_e4_t(1.0f), v, MODE_ZEROING)` 段错误——fp8 标量广播实机不可用。规避：fp8 的 0 值走 uint8 字节路径（`vdup<uint8_t>` 写 0x00）。
- **同一个 CANN 调用的所有 dtype 变体可能一起挂**。fill 与直接 broadcast 生成的是同一行 `simd_inst::vdup<fp8_e4_t>(...)`，所以两者同时崩；排查时按"底层那行 CCE 代码"归类，而不是按上层 op 名字。
- 一个 2048-bit 向量寄存器 = 8-bit 元素 256 lane；`int8` 与 `fp8` lane 数、store 形状相同，**只有寄存器/标量类型不同**。

## 参考

- 查找表与文档索引见 [references/api-lookup.md](references/api-lookup.md)。
