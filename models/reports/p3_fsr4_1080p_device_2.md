# FSR4 4.0.2 1080p 真机验证报告

- status: **fail** (ok=False)
- run_ts: 20261222_130113; started: 2026-12-22T05:01:13Z; finished: 2026-12-22T05:06:09Z
- abort_reason: `output mismatch/missing for passes [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13]`

## Device preflight
- ok: True; issues: []
- adb_state=device root_ok=True boot_id=26dedf3e-08ea-45fa-84f7-a615a0c1101a uptime_s=378646.79
- MemAvailable=8717116 kB (min 3145728); /data free=182221128 kB (min 5242880)
- devlock=True remote_dir=True other_runner_pids=[] host_runner_ok=True
- host staging free=3605188064 kB (min 4194304)

## Plan / runner
- nodes=128698 inputs=12019 plan_bytes=117788392 plan_sha256=acd5a830d6a3a734d416dee5d56f8c8d5a67ce67fbade8675bad312a60f009b5
- auto segmentation: {'schema': 'xmnpu.segmentation.v1', 'plan_nodes': 185541, 'plan_edges': 537496, 'plan_bufs': 1469, 'plan_buf_bytes': 2174834048, 'plan_arg_bytes_est': 63574416, 'max_node_arg_bytes_est': 692, 'node_threshold': 4096, 'arg_bytes_limit': 1622452, 'observed_single_instantiate_limits': {'nodes': 7081, 'arg_bytes': 1622452}, 'triggered': True, 'reason': 'plan exceeds node threshold and arg-byte limit', 'disabled': False, 'requested_split_nodes': None, 'split_nodes': 3000, 'clamped': False, 'segment_count': 62, 'max_segment_nodes': 3000, 'max_segment_arg_bytes_est': 1169152, 'runner_args': ['--split-nodes', '3000', '--no-inspect'], 'runner_command': 'xmnpu_kgraph_run --plan plan.xkg --elf-dir elfs --split-nodes 3000 --no-inspect [--in-file ... --out-file ...]', 'issues': [], 'notes': [], 'ok': True, 'segments_count': 62, 'segments_head': [{'index': 0, 'start': 0, 'end': 3000, 'nodes': 3000, 'arg_bytes_est': 899460}, {'index': 1, 'start': 3000, 'end': 6000, 'nodes': 3000, 'arg_bytes_est': 900000}], 'segments_tail': [{'index': 60, 'start': 180000, 'end': 183000, 'nodes': 3000, 'arg_bytes_est': 890808}, {'index': 61, 'start': 183000, 'end': 185541, 'nodes': 2541, 'arg_bytes_est': 762300}]}
- timeout_s=3600 host_compare=False runner_extra_args='--split-nodes 3000 --no-inspect'
- runner_rc=0 runner_exit=0 runner_timeout=False seconds=141.0
- segments: instantiate=62 launch=62 expected=62; instantiate_ms=25276.5 launch_ms=11046.0

## Output compare (device vs fsr4_ref golden, bitwise)
| pass | out | element_mismatch | total | bytes_mismatch | maxabs | fnv64 |
|---|---|---|---|---|---|---|
| 0 | p0_out | ERROR: device output size mismatch: got 8298496 expected 8294400 | | | | |
| 1 | p01_out | ERROR: device output size mismatch: got 8298496 expected 8294400 | | | | |
| 2 | p02_out | ERROR: device output size mismatch: got 8298496 expected 8294400 | | | | |
| 3 | p3_out | ERROR: device output size mismatch: got 4151296 expected 4147200 | | | | |
| 4 | p04_out | ERROR: device output size mismatch: got 4151296 expected 4147200 | | | | |
| 5 | p05_out | ERROR: device output size mismatch: got 4151296 expected 4147200 | | | | |
| 6 | p6_out | ERROR: device output size mismatch: got 2077696 expected 2073600 | | | | |
| 7 | p07_out | ERROR: device output size mismatch: got 2077696 expected 2073600 | | | | |
| 8 | p08_out | ERROR: device output size mismatch: got 2077696 expected 2073600 | | | | |
| 9 | p09_out | ERROR: device output size mismatch: got 4151296 expected 4147200 | | | | |
| 10 | p10_out | ERROR: device output size mismatch: got 4151296 expected 4147200 | | | | |
| 11 | p11_out | ERROR: device output size mismatch: got 8298496 expected 8294400 | | | | |
| 12 | p12_out | ERROR: device output size mismatch: got 8298496 expected 8294400 | | | | |
| 13 | p13_out | ERROR: device output size mismatch: got 33181696 expected 33177600 | | | | |

## Post-run health
- ok=True boot_id_unchanged=True issues=[]
- root_ok=True boot_id=26dedf3e-08ea-45fa-84f7-a615a0c1101a uptime_s=378941.91 MemAvailable_kb=8976892

## Evidence
- dir: `/vol1/1000/DeepSeek 工作区/小米Pad项目/models/reports/evidence/p3_fsr4_1080p_20261222_130113`
  - `/vol1/1000/DeepSeek 工作区/小米Pad项目/models/reports/evidence/p3_fsr4_1080p_20261222_130113/device.log`
  - `/vol1/1000/DeepSeek 工作区/小米Pad项目/models/reports/evidence/p3_fsr4_1080p_20261222_130113/out_list.txt`
  - `/vol1/1000/DeepSeek 工作区/小米Pad项目/models/reports/evidence/p3_fsr4_1080p_20261222_130113/in_list.txt`
  - `/vol1/1000/DeepSeek 工作区/小米Pad项目/models/reports/evidence/p3_fsr4_1080p_20261222_130113/sha256sums.txt`
