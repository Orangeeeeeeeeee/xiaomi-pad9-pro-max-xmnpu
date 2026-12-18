#include <dlfcn.h>
#include <stdio.h>
#include <stdlib.h>
void *real_midaDeviceGet;
void *real_midaDeviceRelease;
void *real_midaFunctionGetAttributes;
void *real_midaMemoryAddMap;
void *real_midaMemoryAlloc;
void *real_midaMemoryCacheEnd;
void *real_midaMemoryCacheStart;
void *real_midaMemoryFree;
void *real_midaMemoryGetDeviceVa;
void *real_midaMemoryGetPtr;
void *real_midaMemoryMap;
void *real_midaMemorySize;
void *real_midaMemoryUnMap;
void *real_midaModuleDestroy;
void *real_midaModuleGetFunction;
void *real_midaModuleLoad;
void *real_midaModuleLoadData;
void *real_midaProfilerCreate;
void *real_midaProfilerToFile;
void *real_midaReplayCreate;
void *real_midaReplayDestroy;
void *real_midaReplayGenBarementalFile;
void *real_midaReplayGenVectorFile;
void *real_midaReplaySet;
void *real_midaReplaySetOfflineMode;
void *real_midaStreamCreate;
void *real_midaStreamDestroy;
void *real_midaStreamLaunchSubgraph;
void *real_midaStreamLaunchSubgraphAsync;
void *real_midaStreamSynchronize;
void *real_midaSubgraphAddBarrierNode;
void *real_midaSubgraphAddCacheFlushNode;
void *real_midaSubgraphAddFenceWaitNode;
void *real_midaSubgraphAddFenceWriteNode;
void *real_midaSubgraphAddKernelNode;
void *real_midaSubgraphAddL2bAllocNode;
void *real_midaSubgraphAddL2bFreeNode;
void *real_midaSubgraphAddL2bReadNode;
void *real_midaSubgraphAddL2bWriteNode;
void *real_midaSubgraphAddLayerDumpNode;
void *real_midaSubgraphAddNopNode;
void *real_midaSubgraphAddPerfNode;
void *real_midaSubgraphAddQueueWaitNode;
void *real_midaSubgraphAddRouterNode;
void *real_midaSubgraphAddTimeStampNode;
void *real_midaSubgraphCreate;
void *real_midaSubgraphDestroy;
void *real_midaSubgraphDestroyNode;
void *real_midaSubgraphExecClone;
void *real_midaSubgraphExecDestroy;
void *real_midaSubgraphExecDumpDataToFile;
void *real_midaSubgraphExecGetRouterInfo;
void *real_midaSubgraphExecKernelNodeSetParams;
void *real_midaSubgraphExecL2BRWNodeParamsCheck;
void *real_midaSubgraphExecL2BReadNodeSetParams;
void *real_midaSubgraphExecL2BWriteNodeSetParams;
void *real_midaSubgraphExecPrintInfo;
void *real_midaSubgraphExecToVisualize;
void *real_midaSubgraphInstantiate;
void *real_midaSubgraphPrintInfo;
void *real_midaMemoryPartCacheStart;
void *real_midaMemoryPartCacheEnd;

static int (*real_barrier)(void **, void *);
static int barrier_calls = 0;
int midaSubgraphAddBarrierNode(void **out, void *sub) {
    barrier_calls++;
    if (getenv("SHIM_SKIP_BARRIER")) {
        if (barrier_calls <= 3 || (barrier_calls % 50) == 0) fprintf(stderr, "[shim] skip barrier #%d\n", barrier_calls);
        if (out) *out = (void*)0x1;
        return 0;
    }
    if (!real_barrier) { fprintf(stderr, "[shim] no real barrier\n"); return 1; }
    return real_barrier(out, sub);
}
__asm__(
  ".globl midaDeviceGet\n"
  ".type midaDeviceGet, %function\n"
  "midaDeviceGet:\n"
  "adrp x16, :got:real_midaDeviceGet\n"
  "ldr x16, [x16, :got_lo12:real_midaDeviceGet]\n"
  "br x16\n"
  ".globl midaDeviceRelease\n"
  ".type midaDeviceRelease, %function\n"
  "midaDeviceRelease:\n"
  "adrp x16, :got:real_midaDeviceRelease\n"
  "ldr x16, [x16, :got_lo12:real_midaDeviceRelease]\n"
  "br x16\n"
  ".globl midaFunctionGetAttributes\n"
  ".type midaFunctionGetAttributes, %function\n"
  "midaFunctionGetAttributes:\n"
  "adrp x16, :got:real_midaFunctionGetAttributes\n"
  "ldr x16, [x16, :got_lo12:real_midaFunctionGetAttributes]\n"
  "br x16\n"
  ".globl midaMemoryAddMap\n"
  ".type midaMemoryAddMap, %function\n"
  "midaMemoryAddMap:\n"
  "adrp x16, :got:real_midaMemoryAddMap\n"
  "ldr x16, [x16, :got_lo12:real_midaMemoryAddMap]\n"
  "br x16\n"
  ".globl midaMemoryAlloc\n"
  ".type midaMemoryAlloc, %function\n"
  "midaMemoryAlloc:\n"
  "adrp x16, :got:real_midaMemoryAlloc\n"
  "ldr x16, [x16, :got_lo12:real_midaMemoryAlloc]\n"
  "br x16\n"
  ".globl midaMemoryCacheEnd\n"
  ".type midaMemoryCacheEnd, %function\n"
  "midaMemoryCacheEnd:\n"
  "adrp x16, :got:real_midaMemoryCacheEnd\n"
  "ldr x16, [x16, :got_lo12:real_midaMemoryCacheEnd]\n"
  "br x16\n"
  ".globl midaMemoryCacheStart\n"
  ".type midaMemoryCacheStart, %function\n"
  "midaMemoryCacheStart:\n"
  "adrp x16, :got:real_midaMemoryCacheStart\n"
  "ldr x16, [x16, :got_lo12:real_midaMemoryCacheStart]\n"
  "br x16\n"
  ".globl midaMemoryFree\n"
  ".type midaMemoryFree, %function\n"
  "midaMemoryFree:\n"
  "adrp x16, :got:real_midaMemoryFree\n"
  "ldr x16, [x16, :got_lo12:real_midaMemoryFree]\n"
  "br x16\n"
  ".globl midaMemoryGetDeviceVa\n"
  ".type midaMemoryGetDeviceVa, %function\n"
  "midaMemoryGetDeviceVa:\n"
  "adrp x16, :got:real_midaMemoryGetDeviceVa\n"
  "ldr x16, [x16, :got_lo12:real_midaMemoryGetDeviceVa]\n"
  "br x16\n"
  ".globl midaMemoryGetPtr\n"
  ".type midaMemoryGetPtr, %function\n"
  "midaMemoryGetPtr:\n"
  "adrp x16, :got:real_midaMemoryGetPtr\n"
  "ldr x16, [x16, :got_lo12:real_midaMemoryGetPtr]\n"
  "br x16\n"
  ".globl midaMemoryMap\n"
  ".type midaMemoryMap, %function\n"
  "midaMemoryMap:\n"
  "adrp x16, :got:real_midaMemoryMap\n"
  "ldr x16, [x16, :got_lo12:real_midaMemoryMap]\n"
  "br x16\n"
  ".globl midaMemorySize\n"
  ".type midaMemorySize, %function\n"
  "midaMemorySize:\n"
  "adrp x16, :got:real_midaMemorySize\n"
  "ldr x16, [x16, :got_lo12:real_midaMemorySize]\n"
  "br x16\n"
  ".globl midaMemoryUnMap\n"
  ".type midaMemoryUnMap, %function\n"
  "midaMemoryUnMap:\n"
  "adrp x16, :got:real_midaMemoryUnMap\n"
  "ldr x16, [x16, :got_lo12:real_midaMemoryUnMap]\n"
  "br x16\n"
  ".globl midaModuleDestroy\n"
  ".type midaModuleDestroy, %function\n"
  "midaModuleDestroy:\n"
  "adrp x16, :got:real_midaModuleDestroy\n"
  "ldr x16, [x16, :got_lo12:real_midaModuleDestroy]\n"
  "br x16\n"
  ".globl midaModuleGetFunction\n"
  ".type midaModuleGetFunction, %function\n"
  "midaModuleGetFunction:\n"
  "adrp x16, :got:real_midaModuleGetFunction\n"
  "ldr x16, [x16, :got_lo12:real_midaModuleGetFunction]\n"
  "br x16\n"
  ".globl midaModuleLoad\n"
  ".type midaModuleLoad, %function\n"
  "midaModuleLoad:\n"
  "adrp x16, :got:real_midaModuleLoad\n"
  "ldr x16, [x16, :got_lo12:real_midaModuleLoad]\n"
  "br x16\n"
  ".globl midaModuleLoadData\n"
  ".type midaModuleLoadData, %function\n"
  "midaModuleLoadData:\n"
  "adrp x16, :got:real_midaModuleLoadData\n"
  "ldr x16, [x16, :got_lo12:real_midaModuleLoadData]\n"
  "br x16\n"
  ".globl midaProfilerCreate\n"
  ".type midaProfilerCreate, %function\n"
  "midaProfilerCreate:\n"
  "adrp x16, :got:real_midaProfilerCreate\n"
  "ldr x16, [x16, :got_lo12:real_midaProfilerCreate]\n"
  "br x16\n"
  ".globl midaProfilerToFile\n"
  ".type midaProfilerToFile, %function\n"
  "midaProfilerToFile:\n"
  "adrp x16, :got:real_midaProfilerToFile\n"
  "ldr x16, [x16, :got_lo12:real_midaProfilerToFile]\n"
  "br x16\n"
  ".globl midaReplayCreate\n"
  ".type midaReplayCreate, %function\n"
  "midaReplayCreate:\n"
  "adrp x16, :got:real_midaReplayCreate\n"
  "ldr x16, [x16, :got_lo12:real_midaReplayCreate]\n"
  "br x16\n"
  ".globl midaReplayDestroy\n"
  ".type midaReplayDestroy, %function\n"
  "midaReplayDestroy:\n"
  "adrp x16, :got:real_midaReplayDestroy\n"
  "ldr x16, [x16, :got_lo12:real_midaReplayDestroy]\n"
  "br x16\n"
  ".globl midaReplayGenBarementalFile\n"
  ".type midaReplayGenBarementalFile, %function\n"
  "midaReplayGenBarementalFile:\n"
  "adrp x16, :got:real_midaReplayGenBarementalFile\n"
  "ldr x16, [x16, :got_lo12:real_midaReplayGenBarementalFile]\n"
  "br x16\n"
  ".globl midaReplayGenVectorFile\n"
  ".type midaReplayGenVectorFile, %function\n"
  "midaReplayGenVectorFile:\n"
  "adrp x16, :got:real_midaReplayGenVectorFile\n"
  "ldr x16, [x16, :got_lo12:real_midaReplayGenVectorFile]\n"
  "br x16\n"
  ".globl midaReplaySet\n"
  ".type midaReplaySet, %function\n"
  "midaReplaySet:\n"
  "adrp x16, :got:real_midaReplaySet\n"
  "ldr x16, [x16, :got_lo12:real_midaReplaySet]\n"
  "br x16\n"
  ".globl midaReplaySetOfflineMode\n"
  ".type midaReplaySetOfflineMode, %function\n"
  "midaReplaySetOfflineMode:\n"
  "adrp x16, :got:real_midaReplaySetOfflineMode\n"
  "ldr x16, [x16, :got_lo12:real_midaReplaySetOfflineMode]\n"
  "br x16\n"
  ".globl midaStreamCreate\n"
  ".type midaStreamCreate, %function\n"
  "midaStreamCreate:\n"
  "adrp x16, :got:real_midaStreamCreate\n"
  "ldr x16, [x16, :got_lo12:real_midaStreamCreate]\n"
  "br x16\n"
  ".globl midaStreamDestroy\n"
  ".type midaStreamDestroy, %function\n"
  "midaStreamDestroy:\n"
  "adrp x16, :got:real_midaStreamDestroy\n"
  "ldr x16, [x16, :got_lo12:real_midaStreamDestroy]\n"
  "br x16\n"
  ".globl midaStreamLaunchSubgraph\n"
  ".type midaStreamLaunchSubgraph, %function\n"
  "midaStreamLaunchSubgraph:\n"
  "adrp x16, :got:real_midaStreamLaunchSubgraph\n"
  "ldr x16, [x16, :got_lo12:real_midaStreamLaunchSubgraph]\n"
  "br x16\n"
  ".globl midaStreamLaunchSubgraphAsync\n"
  ".type midaStreamLaunchSubgraphAsync, %function\n"
  "midaStreamLaunchSubgraphAsync:\n"
  "adrp x16, :got:real_midaStreamLaunchSubgraphAsync\n"
  "ldr x16, [x16, :got_lo12:real_midaStreamLaunchSubgraphAsync]\n"
  "br x16\n"
  ".globl midaStreamSynchronize\n"
  ".type midaStreamSynchronize, %function\n"
  "midaStreamSynchronize:\n"
  "adrp x16, :got:real_midaStreamSynchronize\n"
  "ldr x16, [x16, :got_lo12:real_midaStreamSynchronize]\n"
  "br x16\n"
  ".globl midaSubgraphAddCacheFlushNode\n"
  ".type midaSubgraphAddCacheFlushNode, %function\n"
  "midaSubgraphAddCacheFlushNode:\n"
  "adrp x16, :got:real_midaSubgraphAddCacheFlushNode\n"
  "ldr x16, [x16, :got_lo12:real_midaSubgraphAddCacheFlushNode]\n"
  "br x16\n"
  ".globl midaSubgraphAddFenceWaitNode\n"
  ".type midaSubgraphAddFenceWaitNode, %function\n"
  "midaSubgraphAddFenceWaitNode:\n"
  "adrp x16, :got:real_midaSubgraphAddFenceWaitNode\n"
  "ldr x16, [x16, :got_lo12:real_midaSubgraphAddFenceWaitNode]\n"
  "br x16\n"
  ".globl midaSubgraphAddFenceWriteNode\n"
  ".type midaSubgraphAddFenceWriteNode, %function\n"
  "midaSubgraphAddFenceWriteNode:\n"
  "adrp x16, :got:real_midaSubgraphAddFenceWriteNode\n"
  "ldr x16, [x16, :got_lo12:real_midaSubgraphAddFenceWriteNode]\n"
  "br x16\n"
  ".globl midaSubgraphAddKernelNode\n"
  ".type midaSubgraphAddKernelNode, %function\n"
  "midaSubgraphAddKernelNode:\n"
  "adrp x16, :got:real_midaSubgraphAddKernelNode\n"
  "ldr x16, [x16, :got_lo12:real_midaSubgraphAddKernelNode]\n"
  "br x16\n"
  ".globl midaSubgraphAddL2bAllocNode\n"
  ".type midaSubgraphAddL2bAllocNode, %function\n"
  "midaSubgraphAddL2bAllocNode:\n"
  "adrp x16, :got:real_midaSubgraphAddL2bAllocNode\n"
  "ldr x16, [x16, :got_lo12:real_midaSubgraphAddL2bAllocNode]\n"
  "br x16\n"
  ".globl midaSubgraphAddL2bFreeNode\n"
  ".type midaSubgraphAddL2bFreeNode, %function\n"
  "midaSubgraphAddL2bFreeNode:\n"
  "adrp x16, :got:real_midaSubgraphAddL2bFreeNode\n"
  "ldr x16, [x16, :got_lo12:real_midaSubgraphAddL2bFreeNode]\n"
  "br x16\n"
  ".globl midaSubgraphAddL2bReadNode\n"
  ".type midaSubgraphAddL2bReadNode, %function\n"
  "midaSubgraphAddL2bReadNode:\n"
  "adrp x16, :got:real_midaSubgraphAddL2bReadNode\n"
  "ldr x16, [x16, :got_lo12:real_midaSubgraphAddL2bReadNode]\n"
  "br x16\n"
  ".globl midaSubgraphAddL2bWriteNode\n"
  ".type midaSubgraphAddL2bWriteNode, %function\n"
  "midaSubgraphAddL2bWriteNode:\n"
  "adrp x16, :got:real_midaSubgraphAddL2bWriteNode\n"
  "ldr x16, [x16, :got_lo12:real_midaSubgraphAddL2bWriteNode]\n"
  "br x16\n"
  ".globl midaSubgraphAddLayerDumpNode\n"
  ".type midaSubgraphAddLayerDumpNode, %function\n"
  "midaSubgraphAddLayerDumpNode:\n"
  "adrp x16, :got:real_midaSubgraphAddLayerDumpNode\n"
  "ldr x16, [x16, :got_lo12:real_midaSubgraphAddLayerDumpNode]\n"
  "br x16\n"
  ".globl midaSubgraphAddNopNode\n"
  ".type midaSubgraphAddNopNode, %function\n"
  "midaSubgraphAddNopNode:\n"
  "adrp x16, :got:real_midaSubgraphAddNopNode\n"
  "ldr x16, [x16, :got_lo12:real_midaSubgraphAddNopNode]\n"
  "br x16\n"
  ".globl midaSubgraphAddPerfNode\n"
  ".type midaSubgraphAddPerfNode, %function\n"
  "midaSubgraphAddPerfNode:\n"
  "adrp x16, :got:real_midaSubgraphAddPerfNode\n"
  "ldr x16, [x16, :got_lo12:real_midaSubgraphAddPerfNode]\n"
  "br x16\n"
  ".globl midaSubgraphAddQueueWaitNode\n"
  ".type midaSubgraphAddQueueWaitNode, %function\n"
  "midaSubgraphAddQueueWaitNode:\n"
  "adrp x16, :got:real_midaSubgraphAddQueueWaitNode\n"
  "ldr x16, [x16, :got_lo12:real_midaSubgraphAddQueueWaitNode]\n"
  "br x16\n"
  ".globl midaSubgraphAddRouterNode\n"
  ".type midaSubgraphAddRouterNode, %function\n"
  "midaSubgraphAddRouterNode:\n"
  "adrp x16, :got:real_midaSubgraphAddRouterNode\n"
  "ldr x16, [x16, :got_lo12:real_midaSubgraphAddRouterNode]\n"
  "br x16\n"
  ".globl midaSubgraphAddTimeStampNode\n"
  ".type midaSubgraphAddTimeStampNode, %function\n"
  "midaSubgraphAddTimeStampNode:\n"
  "adrp x16, :got:real_midaSubgraphAddTimeStampNode\n"
  "ldr x16, [x16, :got_lo12:real_midaSubgraphAddTimeStampNode]\n"
  "br x16\n"
  ".globl midaSubgraphCreate\n"
  ".type midaSubgraphCreate, %function\n"
  "midaSubgraphCreate:\n"
  "adrp x16, :got:real_midaSubgraphCreate\n"
  "ldr x16, [x16, :got_lo12:real_midaSubgraphCreate]\n"
  "br x16\n"
  ".globl midaSubgraphDestroy\n"
  ".type midaSubgraphDestroy, %function\n"
  "midaSubgraphDestroy:\n"
  "adrp x16, :got:real_midaSubgraphDestroy\n"
  "ldr x16, [x16, :got_lo12:real_midaSubgraphDestroy]\n"
  "br x16\n"
  ".globl midaSubgraphDestroyNode\n"
  ".type midaSubgraphDestroyNode, %function\n"
  "midaSubgraphDestroyNode:\n"
  "adrp x16, :got:real_midaSubgraphDestroyNode\n"
  "ldr x16, [x16, :got_lo12:real_midaSubgraphDestroyNode]\n"
  "br x16\n"
  ".globl midaSubgraphExecClone\n"
  ".type midaSubgraphExecClone, %function\n"
  "midaSubgraphExecClone:\n"
  "adrp x16, :got:real_midaSubgraphExecClone\n"
  "ldr x16, [x16, :got_lo12:real_midaSubgraphExecClone]\n"
  "br x16\n"
  ".globl midaSubgraphExecDestroy\n"
  ".type midaSubgraphExecDestroy, %function\n"
  "midaSubgraphExecDestroy:\n"
  "adrp x16, :got:real_midaSubgraphExecDestroy\n"
  "ldr x16, [x16, :got_lo12:real_midaSubgraphExecDestroy]\n"
  "br x16\n"
  ".globl midaSubgraphExecDumpDataToFile\n"
  ".type midaSubgraphExecDumpDataToFile, %function\n"
  "midaSubgraphExecDumpDataToFile:\n"
  "adrp x16, :got:real_midaSubgraphExecDumpDataToFile\n"
  "ldr x16, [x16, :got_lo12:real_midaSubgraphExecDumpDataToFile]\n"
  "br x16\n"
  ".globl midaSubgraphExecGetRouterInfo\n"
  ".type midaSubgraphExecGetRouterInfo, %function\n"
  "midaSubgraphExecGetRouterInfo:\n"
  "adrp x16, :got:real_midaSubgraphExecGetRouterInfo\n"
  "ldr x16, [x16, :got_lo12:real_midaSubgraphExecGetRouterInfo]\n"
  "br x16\n"
  ".globl midaSubgraphExecKernelNodeSetParams\n"
  ".type midaSubgraphExecKernelNodeSetParams, %function\n"
  "midaSubgraphExecKernelNodeSetParams:\n"
  "adrp x16, :got:real_midaSubgraphExecKernelNodeSetParams\n"
  "ldr x16, [x16, :got_lo12:real_midaSubgraphExecKernelNodeSetParams]\n"
  "br x16\n"
  ".globl midaSubgraphExecL2BRWNodeParamsCheck\n"
  ".type midaSubgraphExecL2BRWNodeParamsCheck, %function\n"
  "midaSubgraphExecL2BRWNodeParamsCheck:\n"
  "adrp x16, :got:real_midaSubgraphExecL2BRWNodeParamsCheck\n"
  "ldr x16, [x16, :got_lo12:real_midaSubgraphExecL2BRWNodeParamsCheck]\n"
  "br x16\n"
  ".globl midaSubgraphExecL2BReadNodeSetParams\n"
  ".type midaSubgraphExecL2BReadNodeSetParams, %function\n"
  "midaSubgraphExecL2BReadNodeSetParams:\n"
  "adrp x16, :got:real_midaSubgraphExecL2BReadNodeSetParams\n"
  "ldr x16, [x16, :got_lo12:real_midaSubgraphExecL2BReadNodeSetParams]\n"
  "br x16\n"
  ".globl midaSubgraphExecL2BWriteNodeSetParams\n"
  ".type midaSubgraphExecL2BWriteNodeSetParams, %function\n"
  "midaSubgraphExecL2BWriteNodeSetParams:\n"
  "adrp x16, :got:real_midaSubgraphExecL2BWriteNodeSetParams\n"
  "ldr x16, [x16, :got_lo12:real_midaSubgraphExecL2BWriteNodeSetParams]\n"
  "br x16\n"
  ".globl midaSubgraphExecPrintInfo\n"
  ".type midaSubgraphExecPrintInfo, %function\n"
  "midaSubgraphExecPrintInfo:\n"
  "adrp x16, :got:real_midaSubgraphExecPrintInfo\n"
  "ldr x16, [x16, :got_lo12:real_midaSubgraphExecPrintInfo]\n"
  "br x16\n"
  ".globl midaSubgraphExecToVisualize\n"
  ".type midaSubgraphExecToVisualize, %function\n"
  "midaSubgraphExecToVisualize:\n"
  "adrp x16, :got:real_midaSubgraphExecToVisualize\n"
  "ldr x16, [x16, :got_lo12:real_midaSubgraphExecToVisualize]\n"
  "br x16\n"
  ".globl midaSubgraphInstantiate\n"
  ".type midaSubgraphInstantiate, %function\n"
  "midaSubgraphInstantiate:\n"
  "adrp x16, :got:real_midaSubgraphInstantiate\n"
  "ldr x16, [x16, :got_lo12:real_midaSubgraphInstantiate]\n"
  "br x16\n"
  ".globl midaSubgraphPrintInfo\n"
  ".type midaSubgraphPrintInfo, %function\n"
  "midaSubgraphPrintInfo:\n"
  "adrp x16, :got:real_midaSubgraphPrintInfo\n"
  "ldr x16, [x16, :got_lo12:real_midaSubgraphPrintInfo]\n"
  "br x16\n"
  ".globl midaMemoryPartCacheStart\n"
  ".type midaMemoryPartCacheStart, %function\n"
  "midaMemoryPartCacheStart:\n"
  "adrp x16, :got:real_midaMemoryPartCacheStart\n"
  "ldr x16, [x16, :got_lo12:real_midaMemoryPartCacheStart]\n"
  "br x16\n"
  ".globl midaMemoryPartCacheEnd\n"
  ".type midaMemoryPartCacheEnd, %function\n"
  "midaMemoryPartCacheEnd:\n"
  "adrp x16, :got:real_midaMemoryPartCacheEnd\n"
  "ldr x16, [x16, :got_lo12:real_midaMemoryPartCacheEnd]\n"
  "br x16\n"
);

__attribute__((constructor)) static void init_shim(void) {
    void *h = dlopen("/vendor/lib64/libxnumd.so", RTLD_NOW | RTLD_GLOBAL);
    if (!h) { fprintf(stderr, "[shim] real libxnumd dlopen failed: %s\n", dlerror()); return; }
    fprintf(stderr, "[shim] loaded real libxnumd %p\n", h);
    real_midaDeviceGet = dlsym(h, "midaDeviceGet"); if (!real_midaDeviceGet) fprintf(stderr, "[shim] missing midaDeviceGet\n");
    real_midaDeviceRelease = dlsym(h, "midaDeviceRelease"); if (!real_midaDeviceRelease) fprintf(stderr, "[shim] missing midaDeviceRelease\n");
    real_midaFunctionGetAttributes = dlsym(h, "midaFunctionGetAttributes"); if (!real_midaFunctionGetAttributes) fprintf(stderr, "[shim] missing midaFunctionGetAttributes\n");
    real_midaMemoryAddMap = dlsym(h, "midaMemoryAddMap"); if (!real_midaMemoryAddMap) fprintf(stderr, "[shim] missing midaMemoryAddMap\n");
    real_midaMemoryAlloc = dlsym(h, "midaMemoryAlloc"); if (!real_midaMemoryAlloc) fprintf(stderr, "[shim] missing midaMemoryAlloc\n");
    real_midaMemoryCacheEnd = dlsym(h, "midaMemoryCacheEnd"); if (!real_midaMemoryCacheEnd) fprintf(stderr, "[shim] missing midaMemoryCacheEnd\n");
    real_midaMemoryCacheStart = dlsym(h, "midaMemoryCacheStart"); if (!real_midaMemoryCacheStart) fprintf(stderr, "[shim] missing midaMemoryCacheStart\n");
    real_midaMemoryFree = dlsym(h, "midaMemoryFree"); if (!real_midaMemoryFree) fprintf(stderr, "[shim] missing midaMemoryFree\n");
    real_midaMemoryGetDeviceVa = dlsym(h, "midaMemoryGetDeviceVa"); if (!real_midaMemoryGetDeviceVa) fprintf(stderr, "[shim] missing midaMemoryGetDeviceVa\n");
    real_midaMemoryGetPtr = dlsym(h, "midaMemoryGetPtr"); if (!real_midaMemoryGetPtr) fprintf(stderr, "[shim] missing midaMemoryGetPtr\n");
    real_midaMemoryMap = dlsym(h, "midaMemoryMap"); if (!real_midaMemoryMap) fprintf(stderr, "[shim] missing midaMemoryMap\n");
    real_midaMemorySize = dlsym(h, "midaMemorySize"); if (!real_midaMemorySize) fprintf(stderr, "[shim] missing midaMemorySize\n");
    real_midaMemoryUnMap = dlsym(h, "midaMemoryUnMap"); if (!real_midaMemoryUnMap) fprintf(stderr, "[shim] missing midaMemoryUnMap\n");
    real_midaModuleDestroy = dlsym(h, "midaModuleDestroy"); if (!real_midaModuleDestroy) fprintf(stderr, "[shim] missing midaModuleDestroy\n");
    real_midaModuleGetFunction = dlsym(h, "midaModuleGetFunction"); if (!real_midaModuleGetFunction) fprintf(stderr, "[shim] missing midaModuleGetFunction\n");
    real_midaModuleLoad = dlsym(h, "midaModuleLoad"); if (!real_midaModuleLoad) fprintf(stderr, "[shim] missing midaModuleLoad\n");
    real_midaModuleLoadData = dlsym(h, "midaModuleLoadData"); if (!real_midaModuleLoadData) fprintf(stderr, "[shim] missing midaModuleLoadData\n");
    real_midaProfilerCreate = dlsym(h, "midaProfilerCreate"); if (!real_midaProfilerCreate) fprintf(stderr, "[shim] missing midaProfilerCreate\n");
    real_midaProfilerToFile = dlsym(h, "midaProfilerToFile"); if (!real_midaProfilerToFile) fprintf(stderr, "[shim] missing midaProfilerToFile\n");
    real_midaReplayCreate = dlsym(h, "midaReplayCreate"); if (!real_midaReplayCreate) fprintf(stderr, "[shim] missing midaReplayCreate\n");
    real_midaReplayDestroy = dlsym(h, "midaReplayDestroy"); if (!real_midaReplayDestroy) fprintf(stderr, "[shim] missing midaReplayDestroy\n");
    real_midaReplayGenBarementalFile = dlsym(h, "midaReplayGenBarementalFile"); if (!real_midaReplayGenBarementalFile) fprintf(stderr, "[shim] missing midaReplayGenBarementalFile\n");
    real_midaReplayGenVectorFile = dlsym(h, "midaReplayGenVectorFile"); if (!real_midaReplayGenVectorFile) fprintf(stderr, "[shim] missing midaReplayGenVectorFile\n");
    real_midaReplaySet = dlsym(h, "midaReplaySet"); if (!real_midaReplaySet) fprintf(stderr, "[shim] missing midaReplaySet\n");
    real_midaReplaySetOfflineMode = dlsym(h, "midaReplaySetOfflineMode"); if (!real_midaReplaySetOfflineMode) fprintf(stderr, "[shim] missing midaReplaySetOfflineMode\n");
    real_midaStreamCreate = dlsym(h, "midaStreamCreate"); if (!real_midaStreamCreate) fprintf(stderr, "[shim] missing midaStreamCreate\n");
    real_midaStreamDestroy = dlsym(h, "midaStreamDestroy"); if (!real_midaStreamDestroy) fprintf(stderr, "[shim] missing midaStreamDestroy\n");
    real_midaStreamLaunchSubgraph = dlsym(h, "midaStreamLaunchSubgraph"); if (!real_midaStreamLaunchSubgraph) fprintf(stderr, "[shim] missing midaStreamLaunchSubgraph\n");
    real_midaStreamLaunchSubgraphAsync = dlsym(h, "midaStreamLaunchSubgraphAsync"); if (!real_midaStreamLaunchSubgraphAsync) fprintf(stderr, "[shim] missing midaStreamLaunchSubgraphAsync\n");
    real_midaStreamSynchronize = dlsym(h, "midaStreamSynchronize"); if (!real_midaStreamSynchronize) fprintf(stderr, "[shim] missing midaStreamSynchronize\n");
    real_barrier = reinterpret_cast<decltype(real_barrier)>(dlsym(h, "midaSubgraphAddBarrierNode"));
    real_midaSubgraphAddCacheFlushNode = dlsym(h, "midaSubgraphAddCacheFlushNode"); if (!real_midaSubgraphAddCacheFlushNode) fprintf(stderr, "[shim] missing midaSubgraphAddCacheFlushNode\n");
    real_midaSubgraphAddFenceWaitNode = dlsym(h, "midaSubgraphAddFenceWaitNode"); if (!real_midaSubgraphAddFenceWaitNode) fprintf(stderr, "[shim] missing midaSubgraphAddFenceWaitNode\n");
    real_midaSubgraphAddFenceWriteNode = dlsym(h, "midaSubgraphAddFenceWriteNode"); if (!real_midaSubgraphAddFenceWriteNode) fprintf(stderr, "[shim] missing midaSubgraphAddFenceWriteNode\n");
    real_midaSubgraphAddKernelNode = dlsym(h, "midaSubgraphAddKernelNode"); if (!real_midaSubgraphAddKernelNode) fprintf(stderr, "[shim] missing midaSubgraphAddKernelNode\n");
    real_midaSubgraphAddL2bAllocNode = dlsym(h, "midaSubgraphAddL2bAllocNode"); if (!real_midaSubgraphAddL2bAllocNode) fprintf(stderr, "[shim] missing midaSubgraphAddL2bAllocNode\n");
    real_midaSubgraphAddL2bFreeNode = dlsym(h, "midaSubgraphAddL2bFreeNode"); if (!real_midaSubgraphAddL2bFreeNode) fprintf(stderr, "[shim] missing midaSubgraphAddL2bFreeNode\n");
    real_midaSubgraphAddL2bReadNode = dlsym(h, "midaSubgraphAddL2bReadNode"); if (!real_midaSubgraphAddL2bReadNode) fprintf(stderr, "[shim] missing midaSubgraphAddL2bReadNode\n");
    real_midaSubgraphAddL2bWriteNode = dlsym(h, "midaSubgraphAddL2bWriteNode"); if (!real_midaSubgraphAddL2bWriteNode) fprintf(stderr, "[shim] missing midaSubgraphAddL2bWriteNode\n");
    real_midaSubgraphAddLayerDumpNode = dlsym(h, "midaSubgraphAddLayerDumpNode"); if (!real_midaSubgraphAddLayerDumpNode) fprintf(stderr, "[shim] missing midaSubgraphAddLayerDumpNode\n");
    real_midaSubgraphAddNopNode = dlsym(h, "midaSubgraphAddNopNode"); if (!real_midaSubgraphAddNopNode) fprintf(stderr, "[shim] missing midaSubgraphAddNopNode\n");
    real_midaSubgraphAddPerfNode = dlsym(h, "midaSubgraphAddPerfNode"); if (!real_midaSubgraphAddPerfNode) fprintf(stderr, "[shim] missing midaSubgraphAddPerfNode\n");
    real_midaSubgraphAddQueueWaitNode = dlsym(h, "midaSubgraphAddQueueWaitNode"); if (!real_midaSubgraphAddQueueWaitNode) fprintf(stderr, "[shim] missing midaSubgraphAddQueueWaitNode\n");
    real_midaSubgraphAddRouterNode = dlsym(h, "midaSubgraphAddRouterNode"); if (!real_midaSubgraphAddRouterNode) fprintf(stderr, "[shim] missing midaSubgraphAddRouterNode\n");
    real_midaSubgraphAddTimeStampNode = dlsym(h, "midaSubgraphAddTimeStampNode"); if (!real_midaSubgraphAddTimeStampNode) fprintf(stderr, "[shim] missing midaSubgraphAddTimeStampNode\n");
    real_midaSubgraphCreate = dlsym(h, "midaSubgraphCreate"); if (!real_midaSubgraphCreate) fprintf(stderr, "[shim] missing midaSubgraphCreate\n");
    real_midaSubgraphDestroy = dlsym(h, "midaSubgraphDestroy"); if (!real_midaSubgraphDestroy) fprintf(stderr, "[shim] missing midaSubgraphDestroy\n");
    real_midaSubgraphDestroyNode = dlsym(h, "midaSubgraphDestroyNode"); if (!real_midaSubgraphDestroyNode) fprintf(stderr, "[shim] missing midaSubgraphDestroyNode\n");
    real_midaSubgraphExecClone = dlsym(h, "midaSubgraphExecClone"); if (!real_midaSubgraphExecClone) fprintf(stderr, "[shim] missing midaSubgraphExecClone\n");
    real_midaSubgraphExecDestroy = dlsym(h, "midaSubgraphExecDestroy"); if (!real_midaSubgraphExecDestroy) fprintf(stderr, "[shim] missing midaSubgraphExecDestroy\n");
    real_midaSubgraphExecDumpDataToFile = dlsym(h, "midaSubgraphExecDumpDataToFile"); if (!real_midaSubgraphExecDumpDataToFile) fprintf(stderr, "[shim] missing midaSubgraphExecDumpDataToFile\n");
    real_midaSubgraphExecGetRouterInfo = dlsym(h, "midaSubgraphExecGetRouterInfo"); if (!real_midaSubgraphExecGetRouterInfo) fprintf(stderr, "[shim] missing midaSubgraphExecGetRouterInfo\n");
    real_midaSubgraphExecKernelNodeSetParams = dlsym(h, "midaSubgraphExecKernelNodeSetParams"); if (!real_midaSubgraphExecKernelNodeSetParams) fprintf(stderr, "[shim] missing midaSubgraphExecKernelNodeSetParams\n");
    real_midaSubgraphExecL2BRWNodeParamsCheck = dlsym(h, "midaSubgraphExecL2BRWNodeParamsCheck"); if (!real_midaSubgraphExecL2BRWNodeParamsCheck) fprintf(stderr, "[shim] missing midaSubgraphExecL2BRWNodeParamsCheck\n");
    real_midaSubgraphExecL2BReadNodeSetParams = dlsym(h, "midaSubgraphExecL2BReadNodeSetParams"); if (!real_midaSubgraphExecL2BReadNodeSetParams) fprintf(stderr, "[shim] missing midaSubgraphExecL2BReadNodeSetParams\n");
    real_midaSubgraphExecL2BWriteNodeSetParams = dlsym(h, "midaSubgraphExecL2BWriteNodeSetParams"); if (!real_midaSubgraphExecL2BWriteNodeSetParams) fprintf(stderr, "[shim] missing midaSubgraphExecL2BWriteNodeSetParams\n");
    real_midaSubgraphExecPrintInfo = dlsym(h, "midaSubgraphExecPrintInfo"); if (!real_midaSubgraphExecPrintInfo) fprintf(stderr, "[shim] missing midaSubgraphExecPrintInfo\n");
    real_midaSubgraphExecToVisualize = dlsym(h, "midaSubgraphExecToVisualize"); if (!real_midaSubgraphExecToVisualize) fprintf(stderr, "[shim] missing midaSubgraphExecToVisualize\n");
    real_midaSubgraphInstantiate = dlsym(h, "midaSubgraphInstantiate"); if (!real_midaSubgraphInstantiate) fprintf(stderr, "[shim] missing midaSubgraphInstantiate\n");
    real_midaSubgraphPrintInfo = dlsym(h, "midaSubgraphPrintInfo"); if (!real_midaSubgraphPrintInfo) fprintf(stderr, "[shim] missing midaSubgraphPrintInfo\n");
    real_midaMemoryPartCacheStart = dlsym(h, "midaMemoryPartCacheStart"); if (!real_midaMemoryPartCacheStart) fprintf(stderr, "[shim] missing midaMemoryPartCacheStart\n");
    real_midaMemoryPartCacheEnd = dlsym(h, "midaMemoryPartCacheEnd"); if (!real_midaMemoryPartCacheEnd) fprintf(stderr, "[shim] missing midaMemoryPartCacheEnd\n");
}
