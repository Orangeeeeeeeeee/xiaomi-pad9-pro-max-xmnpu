# xnnl kernel-node 加法原语逆向与真机实测（kn-add）

状态：静态恢复 + 真机验证完成；结论：libxnnl 公开的 kernel-node 加法 API 中，**只有 float32 的 DemoAdd 能经 xnnl 图 API 正确执行**；`xnnlAddDequantAddKernelNode`/`Update` 虽然返回成功，但 xnnl 规划器写出的 TMA 描述符第 0 字带 `bit22=1`，在 O3 固件上导致 kernel-node **静默不写输出**；绕过 xnnl 规划器、直接用 mida 图 API + 去掉 bit22 的 TMA 描述符，则 **DequantAdd(f16 输出) 与 DequantQuant(f32/f16 scale 后缀，int16 输出) 均与 CPU 逐位一致**。libxnnl 内嵌 ELF 中**没有通用 int8+int8 加法 kernel-node**（FSR4 的 int8 ADD_SHIFT 不能直接用现成 kernel-node 完成）。

- 库：`rom/vendor_root/lib64/libxnnl.so`（sha256 `c3f96635…80d8d`，与设备 `/vendor/lib64/libxnnl.so` 一致）；`libxnumd.so` sha256 `135a5fe6…d4c86`。
- 设备：`adb -s 192.168.233.158:5555`，root (u:r:ksu:s0)，`/data/local/tmp/fsr4_npu/kn_add/`。
- 探针源码：`tools/npu/src/xnnl_kn_add_probe.cpp`；产物：`tools/npu/out/xnnl_kn_add_probe`。
- 反汇编证据：`artifacts/xnnl/disasm/kn_*.txt`（地址为库内 VA，arm64 AArch64 ABI）。

---

## 1. 恢复的精确 C 原型

### 1.1 KernelInfo 三件套（`kernel.cpp`，均只做 0/1 校验）

```c
// 0x56eef0, size 220
int xnnlCreateKernelInfo(void **out);
// x0!=NULL 且 *out==NULL 才继续；operator new(0x40, std::nothrow)；
// 成功 *out=ptr 返回 0；任一条件失败打 xnnl error 返回 1。

// 0x56efcc, size 208
int xnnlGetKernelInfo(void *info,
                      uint32_t *dimNb,        // *x1 = *(u32*)(info+0x00)
                      uint64_t *tileSizePtr,  // *x2 = *(u64*)(info+0x08)
                      uint64_t *bindDimPtr,   // *x3 = *(u64*)(info+0x10)
                      void *gridDimOut,       // x4: [0]=*(u64*)(info+0x18), [8]=*(u32*)(info+0x20)
                      void *tbDimOut,         // x5: [0]=*(u64*)(info+0x24), [8]=*(u32*)(info+0x2c)
                      uint64_t *smemSizeByteTB, // *x6 = *(u64*)(info+0x30)
                      uint32_t *traversal);   // *x7 = *(u32*)(info+0x38)
// info==NULL 打 "kernelInfo == nullptr" 返回 1；否则返回 0。
// 注意 gridDimOut/tbDimOut 是 12 字节打包结构（小端，u64+u32 起始于 +0x18/+0x24 的未对齐地址）。

// 0x56f09c, size 176
int xnnlDestroyKernelInfo(void *info);
// info==NULL 打 "kernelInfo == nullptr" 返回 1；
// 若 info+8 非空 delete[](0x83f2b0=_ZdaPv)，若 info+0x10 非空 delete[]，
// 最后 sized delete(info,0x40)（_ZdlPvm），返回 0。
```

内部 0x40 字节布局（`xnnlGetDemoAddKernelInfo` 填充，`xnnlGetKernelInfo` 读取）：

```c
struct XnnlKernelInfo {        // sizeof = 0x40
  uint32_t  dimNb;             // +0x00
  int32_t  *tileSize;          // +0x08  new int32_t[dimNb]
  int32_t  *bindDim;           // +0x10  new int32_t[dimNb]
  uint32_t  gridDim[3];        // +0x18
  uint32_t  tbDim[3];          // +0x24
  uint64_t  smemSizeByteTB;    // +0x30
  uint32_t  traversal;         // +0x38
};
```

真机实测（`mode=info`，R=2/W=512）：
```
xnnlCreateKernelInfo -> 0 ki=0x...
xnnlCreateKernelInfo(2nd on same out) -> 1
xnnlGetDemoAddKernelInfo(ki,a,b,c) -> 0
xnnlGetKernelInfo -> 0 dimNb=4 tile=... bind=... grid={4294967298,1} tb={4294967808,1} smem=131072 traversal=0
  tileSize={1,1,1,512}
  bindDim={0,0,1,0}
xnnlDestroyKernelInfo -> 0
```
即 grid={2,1,1}（打包成 0x100000002, 1）、tb={512,1,1}（0x100000200, 1）、smem=0x20000。

### 1.2 `xnnlGetDemoAddKernelInfo`（0x61736c, size 480）

```c
// aDesc/bDesc/cDesc 是 xnnl 内部 TensorDescriptor*（xnnlSetTensorDescriptor 产出）
int xnnlGetDemoAddKernelInfo(void *info, void *aDesc, void *bDesc, void *cDesc);
// 先 sub_616ad8(a,b,c) 校验，失败返回 1；
// 成功：info->dimNb=4；tileSize=new int{1,1,1,512}（.rodata 0x45280）；
//       bindDim=new int{0,0,1,0}（.rodata 0x452a0）；
//       gridDim={aDesc->dims[2], 1, 1}；tbDim={512,1,1}（.rodata 0x45120={1,1,512,1} 写到 +0x1c）；
//       smemSizeByteTB=0x20000；traversal=0；返回 0。
```
日志行号：`demo_add.cpp:118` ("dimNb = %d, tileSize = [%d,%d,%d,%d], bindDim = [%d,%d,%d,%d]")、`demo_add.cpp:125` ("gridDim = {%d,%d,%d}, tbDim = {%d,%d,%d}, smemSizeByteTB = %ld, traversal = %d")。

校验 `sub_616ad8`（0x616ad8..0x617368）规则：
- a/b/c 非空、rank 相同且都 == 4；
- `shape` 必须都为 `{1, 1, R, 512}`，并且 b/c 各维与 a 相等；a.shape[0]==1、a.shape[1]==1、a.shape[3]==512；b.shape[0]==1、b.shape[1]==1、b.shape[2]==a.shape[2]、b.shape[3]==512；c 同理；
- 三者的 `dataType` 都必须 == 0（`XNNL_DATA_FLOAT`）→ **DemoAdd 仅支持 float32**；
- 可选 box（描述符 `+0x6c` 字节 == 1 时启用）：要求 `boxDim[0]==1`、`boxStart[0]==0`、`boxDim[1]==1`、`boxStart[1]==0`、`boxDim[3]==512`、`boxStart[3]==0`（boxDim 指针在描述符 `+0x70`，boxStart 在 `+0x78`）。
- 误差字符串包括 `aDesc->dataType != XNNL_DATA_FLOAT`、`aDesc->shape[3] != 512`、`bDesc->shape[2] != aDesc->shape[2]`、`aDesc->boxDim[3] != 512` 等。

### 1.3 `xnnlDemoAddCreateKernel`（0x61754c, size 2916=0xb64）— 16 个参数

```c
int xnnlDemoAddCreateKernel(
    void    *handle,          // x0: xnnlCreate() 句柄；[handle+8]!=[handle+0x10] 校验 modules 非空
    void    *subgraph,        // x1: midaSubgraph_t（xnnl 图/subgraph）
    uint32_t subgridId,       // w2: 日志 "subgridId"，并原样作为 midaSubgraphAddKernelNode 第 3 个参数
    uint32_t queueId,         // w3: 日志 "queueId" → 节点参数 +0x4c（mida 里对应字段）
    uint32_t gridId,          // w4: 日志 "gridId"  → 节点参数 +0x48
    uint64_t dispatchDim01,   // x5: low32=dispatch[0], high32=dispatch[1]
    uint64_t dispatchDim2,    // x6: low32=dispatch[2]（高 32 位不用）
    uint64_t reserved_unused, // x7: 本版本函数内未读取（传 0）
    uint64_t baseThdblk01,    // stack arg9  (asml: [x29+0x60]): low32=base[0], high32=base[1]
    uint32_t baseThdblk2,     // stack arg10 (asml: w8=[x29+0x68]): base[2]
    void    *aDesc, uint64_t aVa, // arg11, arg12
    void    *bDesc, uint64_t bVa, // arg13, arg14
    void    *cDesc, uint64_t cVa  // arg15, arg16
);
```
说明：
- 无输出节点句柄参数；节点被加入 subgraph 后函数只返回 0/1/3（3 = UMD 调用失败）。
- 日志 `dispatchDim: {low32(x5), high32(x5), low32(x6)}`、`baseThdblkId: {low32(s0), high32(s0), low32(s1)}`，与上面的拆分一致。
- 三个张量描述符与 VA 分别配对成 a/b/c，经 `0x571e60`（tensor_inst 构建器）各生成一个 0x40B tensor-inst，再向子图传 6 个 kernel 参数（3 个 tensor-inst 指针 + 3 个标量），kernel 名 `"DemoAddKernel"`（ELF22）。
- 内部 helper 链：`0x56dc14` 取 UMD wrapper 单例（0x848c58）→ `0x5765d8(handle,outFn,kernelName)` 按模块表找 kernel（`midaModuleGetFunction` 在 wrapper[+0x120]；找不到返回 0xb）→ `0x5755d8(wrapper, outNodeSlot, subgraph, w2, params)` 调 `midaSubgraphAddKernelNode`（wrapper[+0x20]）。
- 真机结果（`mode=demo`）：R=1/2/3/16、W=512 全部 `xnnlDemoAddCreateKernel -> 0`，CPU 对拍 `mismatches=0 maxulp=0 maxabs=0`（如 R=2/W=512：`mismatches=0/1024 maxulp=0`）。box=1 且 boxDim={1,1,R,512} 亦可；**L2B(memloc=1) 返回 0 但输出未写（全 0）**，建议走 DDR(memloc=0)。

### 1.4 `xnnlAddDequantAddKernelNode`（0x654688, size 1560=0x618）— 10 个参数

```c
int xnnlAddDequantAddKernelNode(
    void    *subgraph,   // x0: midaSubgraph_t
    void    *handle,     // x1: xnnl handle（内部要拿 modules 找 kernel）
    uint32_t w2,         // w2: 原样传入 midaSubgraphAddKernelNode 的第 3 参数（DemoAdd 同名字段 subgridId）
    void    *input,      // x3: Tensor*（f32 输入，形状 [1,1,R,W]）
    void    *scale,      // x4: Tensor*（f32，[1,1,1,W] 或 [1,1,W,1] 逐列）
    void    *bias,       // x5: Tensor*（f32，逐列）
    void    *residual,   // x6: Tensor* 可为 NULL；非空走 DequantAdd，否则走 DequantQuant
    void    *output,     // x7: Tensor*
    void   **outNode,    // stack arg9  (asml [x29+0x60]): 可 NULL；非空写回 node handle
    void    *para        // stack arg10 (asml [x29+0x68]): 可 NULL；非空时由调用者提供 0x1f8+ 的 Para 缓冲，
                         //   规划器会把 kernelName/TMA/参数写入其中（可用于 subsequent Update）
);
```
- 返回：0 成功；1 校验失败；3 UMD 调用失败。**注意：本函数返回 0 不代表 kernel 真会写内存（见第 3 节 bit22）**。
- Tensor 结构（探针 `KnTensor`，sizeof=0x98；`sub_653874` 读到的字段与此一致）：
  ```c
  struct KnTensor {
    int32_t  shape[6];       // +0x00（本例用 [2]=rows, [3]=cols）
    int32_t  box_start[6];   // +0x18
    int32_t  box_dim[6];     // +0x30
    int32_t  rank;           // +0x48
    int32_t  pad0;           // +0x4c
    uint64_t data;           // +0x50 (设备 VA)
    int32_t  layout;         // +0x58
    int32_t  dtype;          // +0x5c（XNNL_DATA_*：0=f32,1=f16,4=i8）
    int32_t  location;       // +0x60（XNNL_MEM_DDR=0,L2B=1）
    uint8_t  hasQuant;       // +0x64
    uint8_t  pad1[3];        // +0x65
    int32_t  pad2, pad3;     // +0x68,+0x6c
    void    *scale;          // +0x70
    int32_t  scaleDtype;     // +0x78
    int32_t  pad4;           // +0x7c
    void    *zp;             // +0x80
    int32_t  zpDtype;        // +0x88
    int32_t  pad5;           // +0x8c
    int32_t  groupwise_cnt;  // +0x90
    int32_t  pad6;           // +0x94
  };
  ```
  规划器在 `sub_653874` 中重点读取：shape、data、dtype、output+0x64 hasQuant、+0x70/+0x78/+0x80 量化字段。
- `sub_653874` 选 kernel 规则：
  - `residual != NULL && output.hasQuant == 0` → kernel `DequantAdd`；按 shape(R=shape[2], W=shape[3]) 命中特化（名字为 R×W）：`DequantAdd_SC_432x1280`（W=1280,R=432）、`_SC_576x640`（R=576,W=640）、`_SC_1152x320`（W=320,R=1152）、`_SC_576x768`（R=576,W=768），否则通用 `DequantAdd`；
  - `residual == NULL && output.hasQuant == 1` → `DequantQuant_<f32|f16>_<s8|s16>`（后缀1=out scale 元素类型，后缀2=out zp 类型）；
  - 其它组合报错 `only support DequantAdd or DequantQuant, hasResdual: %d, hasQuant: %d`。
- Para 布局（0x653874 输出，0x1f8+ 字节，真机 KN_PARA=1 抓取）：
  ```c
  struct Para {
    uint8_t  hasResdual;      // +0x00 必须==1（给 Update 用）
    uint8_t  hasQuant;        // +0x01 必须==0
    uint32_t cols, rows;      // +0x08, +0x0c
    void    *scalePtr;        // +0x10
    void    *zpPtr;           // +0x18
    char     kernelName[?];   // +0x20（libc++ SSO string，24B）
    uint8_t  tma[5][0x40];    // +0x38,+0x78,+0xb8,+0xf8,+0x138（in,scale,bias,res,out 的 TMA 描述符）
    void    *argsVec[3];      // +0x178 begin/end/cap（xparam 数组，7项×16B）
    struct XnnlKernelNodeParams node; // +0x190，0x58 字节
  };
  ```
  真机抓到 node（R=2,W=8,out HALF）：
  `dispatchDim={1,1,1} thdblkDim={128,1,1} baseThdblkId={0,0,0} gridDim={1,1,1} sharedMemBytes=0x20000 func=... params=... subGridId=0 gridId=0 interleave=1 traversal=1`。
  argsVec 内容（7 个 xparam，16B each: ptr,size,type）：5 个 `{tma[i],64,type=1}` + `{&W,4,0}` + `{&R,4,0}`（DequantAdd）；DequantQuant 为 4 个 TMA + 2 个 u32 + 2 个 `{&scalar_or_ptr,8,0}`（out_scale 与 out_zp）。

### 1.5 `xnnlUpdateDequantAddKernelNode`（0x654d30, size 864=0x360）

```c
int xnnlUpdateDequantAddKernelNode(
    void *node,        // x0: AddDequantAddKernelNode 返回的 node handle
    void *para,        // x1: Para*（para[0]==1 且 para[1]==0 必须成立）
    void *handle,      // x2: xnnl handle
    void *pNewScale,   // x3: 新 scale 缓冲地址（写入 para+0x10）
    void *pNewZp       // x4: 新 zp 地址（写入 para+0x18）
);
// 日志："[Update] -- update node %p, pNewScale: %p, pNewZp: %p"
// 校验 para!=NULL、para->hasResdual==1、para->hasQuant==0；
// 更新 para+0x10/+0x18，若 argsVec 非空则修补对应 entry 的 data 指针，
// 调 0x575c68(wrapper, node, handle?, para+0x190) → 成功 0，校验失败 1，UMD 失败 3。
```
真机实测：在 `xnnlAddDequantAddKernelNode(..., para=非空, outNode=非空)` 后调用 update → 返回 **3**（校验通过、UMD 更新失败；输出仍 0 字节变化）。推测与节点尚未 instantiate/更新时机或 UMD 对该节点参数限制有关，未继续深挖（由于 bit22 问题该路径本来就无输出）。

---

## 2. DequantAdd / DequantQuant 真实 kernel 语义（raw mida 验证）

ELF 索引 `23`（`xnnlGetDiscreteElfName(23)`，`dequant_add.mida` 59536B）含 9 个 kernel：`DequantAdd`、`DequantAdd_SC_432x1280/576x640/1152x320/576x768`、`DequantQuant_{f16,f32}_{s8,s16}`。
ABI（`artifacts/xnnl/kernel_abi_all.json`）：DequantAdd 族 7 参 `[u64×5, u32×2]`；DequantQuant 族 8 参 `[u64×4, u32×2, u64×2]`（`u64` 是 TMA 描述符指针，不是裸指针；标量在 xparam 里以 size=4/8 传递）。
- DequantAdd 公式（CPU 逐位对拍）：
  `out_f16[i] = f16( f32(in_f32[i]) * scale_f32[i % W] + bias_f32[i % W] + f32(residual_f16[i]) )`
  - 逐列 scale/bias；residual 为 f16 张量；输出 f16（2B/元素）。TMA fmt：in/scale/bias=3(4B)，residual=2(2B)，out=2(2B)。
  - 真机验证（raw path，tflags=0）：W=8,R=2（16 元素）、W=17,R=3（51 元素）、W=512,R=2（1024 元素）均 `CPU check f16: n=... mismatches=0`；`RAW_OFMT=3` 会按 4B/元素拷贝导致 f16 半字错位（garbage），必须 fmt=2。
- DequantQuant 公式：
  `out_i16[i] = clamp_i16( round_half_away_from_zero((in_f32[i]*scale_f32[i%W] + bias_f32[i%W]) / out_scale) + out_zp )`
  - `out_scale` 由 kernel 名后缀 1 决定：`f32` 读 4B float，`f16` 读 2B half（真机两者在小值上一致；f16 变体对 f32 bits 误读会产生饱和 -32768）；
  - `out_zp` 由后缀 2 决定：`s8` 读 1 字节（signed），`s16` 读 2 字节（signed）；
  - 输出恒为 int16（2B/元素，TMA fmt=2）；四舍五入为 round-half-away-from-zero（-128.5→-129，-12.5→-13），**先 round 再加 zp**（x/oq=-0.5, zp=3 → 2，不是 3）；饱和为 int16 `[-32768,32767]`（无 int8 饱和）。
  - 真机：`DequantQuant_f32_s8` OQ=31,ZP=3 得 `2 2 2 2 2 3 3 3`；`_f16_s8`（scale 写 f16）同值；`_f32_s16` ZP=259 得 `base+259`；OQ=0.002 大值饱和到 -32768。
- `raw_tma` 描述符（64B）实测可用布局（与 xnnl 规划器 dump 逐字节一致，唯一差别 bit22）：
  ```
  bytes 0..3   word0 = (fmt & 7) | (3<<3) | (gid<<5) | (1<<26) | [可选 0x400000]
  bytes 8..19  6×u16: p1[0..2], p2[0..2]（in/res: p1=p2={W,R,1}; scale/bias: {AW,1,1}）
  byte 20      p2[3] & 0xff
  bytes 21..26 VA 40-bit: p24(va & 0xffffff), p16((va>>24)&0xffff)
  bytes 26..31 p3[0..2] u16（{W,R,1} 或 {AW,1,1}）
  bytes 32..33 p3[3] 重复两次
  bytes 34..39 p3[0..2] 再次重复
  ```
  fmt 语义（TMA 每元素传输字节数）：3=4B(f32)，2=2B(f16/i16)，1=1B(i8)。
  gid：in=0, scale=1, bias=2, residual=3, out=4（DequantQuant: in=0, scale=1, bias=2, out=3）。

---

## 3. 关键发现：TMA 描述符 bit22 导致 xnnl 路径静默无输出

- xnnl 规划器（`sub_6544e4` 在构建 TMA 时）对全部 5 个 TMA 描述符都在 word0 置 `0x00400000`（bit22=1）：
  - 真机 KN_PARA=1 抓到 word0：in `0x0440001b`、scale `0x0440003b`、bias `0x0440005b`、res `0x0440007a`、out `0x0440009a`（low3=fmt：3,3,3,2,2；bit22 全部为 1）。
- raw 实验（完全相同的 64B 描述符与 kernel 节点，只改 word0 的 bit22）：
  - `RAW_TFLAGS=0`（bit22=0）：DequantAdd/DequantQuant 正常执行并写输出，CPU 逐位一致（mismatches=0）。
  - `RAW_TFLAGS=1`（bit22=1，等同 xnnl 描述符）：kernel-node 仍返回 0、launch/sync 都是 0，但输出缓冲 0 字节变化（保持 0x55），`CPU check mismatches=n`。
- 因此 `xnnlAddDequantAddKernelNode(...) -> 0` 后 instantiate/launch/sync 全 0，输出不变（HALF out 也试过：`in=2 f32, aux=0 f32, res=1 f16, out_dtype=1 HALF` → node 非空，`out changed bytes=0`）。
- 结论：**当前 O3 固件/UMD 上，xnnl 公开 DequantAdd/DequantQuant 节点的规划器描述符无法驱动 TMA 写内存；要跑 DequantAdd/Quant 必须绕过 xnnl 规划器，自己用 mida API 建 kernel-node 并把 bit22 清 0。** DemoAdd 不使用 TMA 描述符（直接 3 个 tensor-inst + 标量），不受影响。

---

## 4. 真机可用配方（raw mida kernel-node）

`mode=rawdq`（DequantAdd）与 `mode=rawqq`（DequantQuant）已验证的流程：
1. `xnnlGetDiscreteElfData(23,&elf)` + `xnnlGetDiscreteElfSize(23,&sz)`；
2. `midaModuleLoadData(&mod, dev, elf, sz)`；`midaModuleGetFunction(&fn, mod, "DequantAdd"/"DequantQuant_f32_s8")`；
3. 固定结构（与 `xnnl_kn_add_probe.cpp:659+` 一致）：
   ```c
   struct xparam { void *data; uint32_t size; uint32_t type; }; // type 1=TMA(64B), 0=标量
   struct xnode {
     uint32_t dispatchDim[3], thdblkDim[3], baseThdblkId[3], gridDim[3];
     uint32_t sharedMemBytes, reserved34;
     void    *func;
     xparam  *params;
     uint32_t subGridId, gridId, interleave, traversal;
   };
   ```
   DequantAdd：`dispatchDim={G,1,1}`（G=1）、`thdblkDim={128,1,1}`、`gridDim={1,1,1}`（或 {G,1,1}）、`sharedMemBytes=0x20000`、`interleave=1`、`traversal=1`、`params` 7 项（5×TMA + W u32 + R u32）。DequantQuant：params 8 项（4×TMA + W u32 + R u32 + out_scale ptr + out_zp ptr）。
4. `midaGraphCreate(&graph, dev)` → `midaGraphAddKernelNode(&node, graph, NULL, 0, &xnode)` → `midaGraphInstantiate(&exec, graph)` → `midaStreamLaunchGraphAsync(exec, NULL, stream)` → `midaStreamSync(stream)` + `midaDeviceSynchronize(dev)`。
5. 数据缓冲：`midaMemAlloc(...)` 后用 `midaMemCacheStart/End` 包裹 CPU 读写（这是前一轮发现的缓存一致性要求）。
6. TMA 描述符按第 2 节 `raw_tma` 构造，**word0 bit22 必须为 0**（`RAW_TFLAGS=0`）。

注意：raw 方式需要自己掌握 ELF 加载与 mida 图 API，但可在同一进程里与 xnnl 的 conv 等其它路径并存（各自管理 graph/exec）；若要把 DequantAdd 与 xnnl conv 放进同一条 xnnl 图，目前没有公开 API 能把带自定义 TMA 描述符的 kernel-node 插入 xnnl 规划图（xnnlAddDequantAddKernelNode 的 TMA 由规划器内部写死 bit22）。

---

## 5. 构建 / 运行命令与实测输出

构建：
```bash
cd "/vol1/1000/DeepSeek 工作区/小米Pad项目"
NDK=tools/android-ndk-r27c/toolchains/llvm/prebuilt/linux-x86_64/bin
$NDK/aarch64-linux-android35-clang++ -std=c++17 -O2 -fPIE -pie \
  -Wl,--dynamic-linker=/system/bin/linker64 -Wl,--allow-shlib-undefined \
  -Wl,-rpath,/vendor/lib64:/system/lib64 \
  tools/npu/src/xnnl_kn_add_probe.cpp -ldl -o tools/npu/out/xnnl_kn_add_probe
adb -s 192.168.233.158:5555 push tools/npu/out/xnnl_kn_add_probe /data/local/tmp/fsr4_npu/kn_add/
```
真机执行（所有运行加 `timeout 20/30`；`LD_LIBRARY_PATH` 需先指向 push 目录再系统库）：
```bash
adb -s 192.168.233.158:5555 shell 'cd /data/local/tmp/fsr4_npu/kn_add && \
  export LD_LIBRARY_PATH=/data/local/tmp/fsr4_npu/kn_add:/vendor/lib64:/system/lib64
  # 1) KernelInfo 三件套 + GetDemoAddKernelInfo
  KN_ROWS=2 KN_COLS=512 KN_BOX=0 timeout 20 ./xnnl_kn_add_probe info
  # 2) DemoAdd (f32) CPU 对拍
  KN_ROWS=2 KN_COLS=512 KN_BOX=0 KN_LOG=0 timeout 20 ./xnnl_kn_add_probe demo
  # 3) xnnl DequantAdd（返回 0 但输出不变；含 Update 测试）
  KN_IN_KIND=2 KN_AUX_KIND=0 KN_RES_KIND=1 KN_OUT_DTYPE=1 KN_ROWS=2 KN_COLS=8 \
    KN_NONULL=1 KN_PARA=1 KN_UPDATE=1 KN_LOG=0 timeout 20 ./xnnl_kn_add_probe dequant
  # 4) raw mida DequantAdd（bit22=0）CPU 逐位对拍
  RAW_TFLAGS=0 RAW_OFMT=2 RAW_W=8 RAW_R=2 RAW_PAT=1 KN_LOG=0 timeout 20 ./xnnl_kn_add_probe rawdq
  # 5) raw mida DequantQuant（bit22=0）
  RAW_NAME=DequantQuant_f32_s8 RAW_TFLAGS=0 RAW_OFMT=2 RAW_W=8 RAW_R=1 RAW_INPAT=1 \
    RAW_QSPREAD=0 RAW_OQ0=31.0 RAW_ZKIND=0 RAW_ZP0=3 KN_LOG=0 timeout 20 ./xnnl_kn_add_probe rawqq'
```
关键输出摘录：
```
# info
xnnlGetDemoAddKernelInfo(ki,a,b,c) -> 0
xnnlGetKernelInfo -> 0 dimNb=4 ... grid={4294967298,1} tb={4294967808,1} smem=131072 traversal=0
  tileSize={1,1,1,512}  bindDim={0,0,1,0}

# demo (R=2,W=512)
xnnlDemoAddCreateKernel -> 0
compare vs cpu a+b: mismatches=0/1024 maxulp=0 maxabs=0

# dequant xnnl (out HALF, para+update)
xnnlAddDequantAddKernelNode(in=2 aux=0 res=1 out_dtype=1 out_q=0 para=0x...d3d0) -> 0 node=0x...9570
xnnlUpdateDequantAddKernelNode(...,scale=0x457000,zp=0x458000) -> 3
out changed bytes=0 first=-1

# rawdq tflags=0 (R=8x2 / 17x3 / 512x2)
CPU check f16: n=16 mismatches=0
CPU check f16: n=51 mismatches=0
CPU check f16: n=1024 mismatches=0
# rawdq tflags=1 (bit22=1，对照)
raw out changed=0 first=-1
CPU check f16: n=16 mismatches=16

# rawqq DequantQuant_f32_s8 OQ=31, ZP=3
out i16: 2 2 2 2 2 3 3 3     # x/oq=-0.5 先 round 得 -1，再加 3 → 2
```

探针模式/开关（`xnnl_kn_add_probe.cpp`）：
- `info`：KernelInfo + GetDemoAddKernelInfo；
- `demo`：`KN_ROWS/KN_COLS/KN_BOX/KN_LAYOUT/KN_MEMLOC/KN_DISP0..2/KN_BASE0..2/KN_X7/KN_W2..4`；
- `dequant`：`KN_IN_KIND`(0=i8,1=f16,2=f32)、`KN_AUX_KIND`、`KN_RES_KIND`(-1 none,0 f32,1 f16,2 i8)、`KN_OUT_DTYPE`(0 f32,1 half,4 i8)、`KN_OUT_Q/KN_OUT_SD/KN_OUT_ZD`、`KN_PARA`、`KN_NONULL`、`KN_UPDATE`、`KN_W2`；
- `rawdq`/`rawqq`：`RAW_IDX/RAW_NAME/RAW_W/RAW_R/RAW_G/RAW_TB/RAW_AUXW/RAW_IFMT/RAW_SFMT/RAW_BFMT/RAW_RFMT/RAW_OFMT/RAW_TFLAGS/RAW_INTER/RAW_TRV/RAW_PAT/RAW_INPAT/RAW_QSPREAD/RAW_OQ0/RAW_OZ0/RAW_QKIND/RAW_ZKIND/RAW_ZP0`；
- `elfs/kfind/mods`：ELF 与模块/函数查询诊断。

---

## 6. 对 FSR4 整图的意义 / 剩余可行路径

1. **通用 int8+int8 add 缺失**：libxnnl 内嵌的 46 个 ELF 中，与加法相关的 kernel 只有：
   - `elf22 DemoAddKernel`（仅 f32，且 API 要求 shape `[1,1,R,512]` 三输入同为 f32）；
   - `elf23 DequantAdd/DequantAdd_SC_*`（f32 输入×scale+bias + f16 residual → f16 输出）与 `DequantQuant_*`（f32 输入×scale+bias → int16 输出）；
   - `elf27 FA_OAddFP16/FP32`（FlashAttention 专用，非通用加法）；
   - `elf55 TransposeQuantAddKernel{Int8,Half,Float,Int16,...}`（Swin 专用 subgraph-node，含 transpose+quant+add 语义，参数 22 个，非通用二元加法）。
   没有 `Add<T>` 通用 int8 kernel-node；FSR4 的 6 个 `ADD_SHIFT`（int8 + int8/移位）与 D2S_ADD 无法用现成 kernel-node 直接映射。
2. **DequantAdd/DequantQuant 可作为 f32→f16 / 量化→int16 的融合节点**：若整图改走 f16/f32 分支，DequantAdd（1×scale+bias 加 residual）可直接充当 "f32 张量 + f16 residual" 的逐列加法；但其输入必须是 f32（fmt=3 读 4B），不能直接吃 int8 conv 输出。
3. **bit22 绕过**：raw mida 路径已验证可用（tflags=0），可作为独立子图执行；若需要与 xnnl conv 同图交替执行，需要：
   - 方案 A：在 UMD/graph 层把 xnnl 规划器生成的 TMA 描述符 word0 的 bit22 清掉（例如在 `xnnlAddDequantAddKernelNode` 返回后通过 para 指针定位 argsVec/TMA 并清 bit22——注意节点参数已被 UMD 拷贝，需确认 `UpdateKernelNode` 路径能否回写；当前 Update 返回 3）；
   - 方案 B：全部算子走 raw mida 图（xnnl conv 的 kernel ELF 与参数打包也按 raw TMA/xparam 方式复用）；工作量较大但绕开 xnnl 规划器 bug；
   - 方案 C：如果硬件/UMD 对 bit22 的语义是 “TMA 描述符由某个特定模式消费”，可继续逆向 `midaGraphAddKernelNode`/`midaSubgraphAddKernelNode` 对 TMA 的预处理（但 raw 实验已证明同一 API 下 tflags=0 可工作，最直接就是避免置 bit22）。
4. **未决/阻塞项**：
   - `xnnlUpdateDequantAddKernelNode` 在真机返回 3（UMD 更新失败），原因未定位；因 add 路径本身被 bit22 阻断，仅影响动态换 scale/zp 的用法。
   - `xnnlAddDequantAddKernelNode` 传入 `hasQuant=1`（DequantQuant 分支）时需给 output tensor 的 `+0x64` 标志与 scale/zp 字段，探针未走通该 xnnl 分支（raw 侧已完全验证公式）；静态规划器逻辑已恢复（见 1.4）。
   - DequantAdd/Quant 的 `in/scale/bias` 是否还能接受 f16 TMA fmt 输入：内核按 f32 读 smem，未做独立 f16 输入变体测试（raw 侧只有 f32 输入 x 变体 scale 的输出后缀）；从 `kernelName` 后缀看仅 scale 类型可切 f16。
   - 所有 raw 测试中 `midaGraphAddKernelNode` 的 `np.subGridId/gridId` 传 0，是否影响多核/多块调度未测（单 tile 1×1×1 launch 已正确）。
