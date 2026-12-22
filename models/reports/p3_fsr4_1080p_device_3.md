# FSR4 4.0.2 1080p 真机验证报告

- status: **pass** (ok=True)
- run_ts: 20261222_141654; started: 2026-12-22T06:16:54Z; finished: 2026-12-22T06:22:19Z

## Device preflight
- ok: True; issues: []
- adb_state=device root_ok=True boot_id=26dedf3e-08ea-45fa-84f7-a615a0c1101a uptime_s=383187.84
- MemAvailable=8967992 kB (min 3145728); /data free=182137200 kB (min 5242880)
- devlock=True remote_dir=True other_runner_pids=[] host_runner_ok=True
- host staging free=3604945076 kB (min 4194304)

## Plan / runner
- nodes=128698 inputs=12019 plan_bytes=118404990 plan_sha256=c1d510984daac1e20a62c23a33e9578089d7a7d8bb0d30e075cd97d0e36363bc
- auto segmentation: {'schema': 'xmnpu.segmentation.v1', 'plan_nodes': 185541, 'plan_edges': 558244, 'plan_bufs': 1469, 'plan_buf_bytes': 2174866816, 'plan_arg_bytes_est': 63574416, 'max_node_arg_bytes_est': 692, 'node_threshold': 4096, 'arg_bytes_limit': 1622452, 'observed_single_instantiate_limits': {'nodes': 7081, 'arg_bytes': 1622452}, 'triggered': True, 'reason': 'plan exceeds node threshold and arg-byte limit', 'disabled': False, 'requested_split_nodes': None, 'split_nodes': 3000, 'clamped': False, 'segment_count': 62, 'max_segment_nodes': 3000, 'max_segment_arg_bytes_est': 1169152, 'runner_args': ['--split-nodes', '3000', '--no-inspect'], 'runner_command': 'xmnpu_kgraph_run --plan plan.xkg --elf-dir elfs --split-nodes 3000 --no-inspect [--in-file ... --out-file ...]', 'issues': [], 'notes': [], 'ok': True, 'segments_count': 62, 'segments_head': [{'index': 0, 'start': 0, 'end': 3000, 'nodes': 3000, 'arg_bytes_est': 899460}, {'index': 1, 'start': 3000, 'end': 6000, 'nodes': 3000, 'arg_bytes_est': 900000}], 'segments_tail': [{'index': 60, 'start': 180000, 'end': 183000, 'nodes': 3000, 'arg_bytes_est': 890808}, {'index': 61, 'start': 183000, 'end': 185541, 'nodes': 2541, 'arg_bytes_est': 762300}]}
- timeout_s=3600 host_compare=False runner_extra_args='--split-nodes 3000 --no-inspect'
- runner_rc=0 runner_exit=0 runner_timeout=False seconds=167.9
- segments: instantiate=62 launch=62 expected=62; instantiate_ms=25082.5 launch_ms=10991.1

## Output compare (device vs fsr4_ref golden, bitwise)
| pass | out | element_mismatch | total | bytes_mismatch | maxabs | fnv64 |
|---|---|---|---|---|---|---|
| 0 | p0_out | 0 | 8294400 | 0 | 0.0 | b63f672068a893a4 |
| 1 | p01_out | 0 | 8294400 | 0 | 0.0 | b845b0cb4eeb7b16 |
| 2 | p02_out | 0 | 8294400 | 0 | 0.0 | 9cccd8ef7f802567 |
| 3 | p3_out | 0 | 4147200 | 0 | 0.0 | 89299b28f6445d5c |
| 4 | p04_out | 0 | 4147200 | 0 | 0.0 | 2284aeeadf22312f |
| 5 | p05_out | 0 | 4147200 | 0 | 0.0 | 32f6d31d6f679e30 |
| 6 | p6_out | 0 | 2073600 | 0 | 0.0 | ebed9b7f3174778a |
| 7 | p07_out | 0 | 2073600 | 0 | 0.0 | 588f7c4ddf593e0d |
| 8 | p08_out | 0 | 2073600 | 0 | 0.0 | 6fb5dece424776ef |
| 9 | p09_out | 0 | 4147200 | 0 | 0.0 | f67c4364bbb92f7d |
| 10 | p10_out | 0 | 4147200 | 0 | 0.0 | 45b31d7bca799055 |
| 11 | p11_out | 0 | 8294400 | 0 | 0.0 | 42aa75afbbd3a52b |
| 12 | p12_out | 0 | 8294400 | 0 | 0.0 | fd4183edb4213099 |
| 13 | p13_out | 0 | 16588800 | 0 | 0.0 | d9e5a5d1054db4f9 |

## Post-run health
- ok=True boot_id_unchanged=True issues=[]
- root_ok=True boot_id=26dedf3e-08ea-45fa-84f7-a615a0c1101a uptime_s=383512.17 MemAvailable_kb=9153592

## Evidence
- dir: `/vol1/1000/DeepSeek 工作区/小米Pad项目/models/reports/evidence/p3_fsr4_1080p_20261222_141654`
  - `/vol1/1000/DeepSeek 工作区/小米Pad项目/models/reports/evidence/p3_fsr4_1080p_20261222_141654/device.log`
  - `/vol1/1000/DeepSeek 工作区/小米Pad项目/models/reports/evidence/p3_fsr4_1080p_20261222_141654/out_list.txt`
  - `/vol1/1000/DeepSeek 工作区/小米Pad项目/models/reports/evidence/p3_fsr4_1080p_20261222_141654/in_list.txt`
  - `/vol1/1000/DeepSeek 工作区/小米Pad项目/models/reports/evidence/p3_fsr4_1080p_20261222_141654/sha256sums.txt`
