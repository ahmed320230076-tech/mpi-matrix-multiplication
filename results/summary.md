# Results

Made by `experiments/report.py` from the CSV files in this folder.

## The kernels, one computer

| size | kernel | split | processes | seconds | GFLOP/s |
| --- | --- | --- | --- | --- | --- |
| 1024 | textbook | - | 1 | 2.97 (2.78 to 3.24) | 0.723 |
| 1024 | ordered | - | 1 | 0.335 (0.328 to 0.358) | 6.41 |
| 1024 | packed | - | 1 | 0.0441 (0.0441 to 0.0451) | 48.7 |
| 1024 | textbook | rows | 4 | 2.12 (1.71 to 2.49) | 1.01 |
| 1024 | textbook | rows | 8 | 1.5 (1.48 to 1.77) | 1.43 |
| 1024 | ordered | rows | 4 | 0.204 (0.202 to 0.275) | 10.5 |
| 1024 | ordered | rows | 8 | 0.213 (0.21 to 0.235) | 10.1 |
| 1024 | packed | rows | 4 | 0.0258 (0.0217 to 0.0272) | 83.2 |
| 1024 | packed | rows | 8 | 0.0222 (0.0214 to 0.0251) | 96.7 |
| 1024 | NumPy, 1 thread | - | 1 | 0.0384 (0.0374 to 0.0432) | 56 |
| 1024 | NumPy, 8 threads | - | 1 | 0.0118 (0.0113 to 0.013) | 182 |
| 2048 | NumPy, 1 thread | - | 1 | 0.297 (0.292 to 0.325) | 57.9 |
| 2048 | NumPy, 8 threads | - | 1 | 0.105 (0.0932 to 0.108) | 163 |
| 2048 | packed | - | 1 | 0.367 (0.354 to 0.374) | 46.9 |

Median (min to max) of 5 launches.

## Is 1024 a special size?

| size | textbook, s | ordered, s | packed, s | textbook / packed |
| --- | --- | --- | --- | --- |
| 1000 | 1.19 (1.19 to 1.2) | 0.312 (0.305 to 0.332) | 0.0388 (0.0385 to 0.0395) | 30.8 |
| 1023 | 1.53 (1.5 to 1.71) | 0.338 (0.332 to 0.398) | 0.0419 (0.0417 to 0.0435) | 36.5 |
| 1024 | 2.88 (2.76 to 2.95) | 0.333 (0.328 to 0.337) | 0.0441 (0.0439 to 0.0486) | 65.1 |
| 1025 | 1.56 (1.53 to 1.7) | 0.329 (0.323 to 0.35) | 0.0444 (0.0438 to 0.0483) | 35.2 |

One process. Seconds, median (min to max) of 5 launches.

## More processes

One process without a split, size 2048: 0.367 (0.354 to 0.374) s.

Seconds, median (min to max) of 5 launches:

| processes | rows each | rows once | demand once | summa | cannon |
| --- | --- | --- | --- | --- | --- |
| 1 | 0.361 (0.354 to 0.379) | 0.37 (0.355 to 0.385) | 0.349 (0.335 to 0.394) | - | - |
| 2 | 0.213 (0.211 to 0.234) | 0.235 (0.22 to 0.294) | 0.195 (0.189 to 0.235) | 0.245 (0.201 to 0.269) | - |
| 3 | 0.201 (0.192 to 0.227) | 0.185 (0.171 to 0.214) | 0.179 (0.177 to 0.191) | 0.209 (0.188 to 0.212) | - |
| 4 | 0.18 (0.166 to 0.197) | 0.183 (0.177 to 0.2) | 0.165 (0.154 to 0.21) | 0.18 (0.166 to 0.287) | 0.18 (0.177 to 0.207) |
| 5 | 0.191 (0.185 to 0.203) | 0.164 (0.16 to 0.177) | 0.153 (0.15 to 0.162) | 0.189 (0.186 to 0.205) | - |
| 6 | 0.179 (0.168 to 0.198) | 0.163 (0.152 to 0.173) | 0.151 (0.147 to 0.215) | 0.168 (0.159 to 0.241) | - |
| 7 | 0.196 (0.18 to 0.267) | 0.164 (0.145 to 0.246) | 0.149 (0.148 to 0.185) | 0.188 (0.178 to 0.202) | - |
| 8 | 0.203 (0.189 to 0.234) | 0.171 (0.143 to 0.193) | 0.197 (0.173 to 0.205) | 0.164 (0.156 to 0.283) | - |

Speed-up, median (min to max) of 5 launches:

| processes | rows each | rows once | demand once | summa | cannon | ceiling |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | 1.02 (0.968 to 1.04) | 0.991 (0.952 to 1.03) | 1.05 (0.929 to 1.09) | - | - | 1 |
| 2 | 1.72 (1.56 to 1.74) | 1.56 (1.25 to 1.67) | 1.88 (1.56 to 1.94) | 1.5 (1.36 to 1.82) | - | 1.79 |
| 3 | 1.82 (1.61 to 1.91) | 1.98 (1.72 to 2.15) | 2.04 (1.92 to 2.07) | 1.75 (1.73 to 1.95) | - | 2.31 |
| 4 | 2.04 (1.86 to 2.21) | 2 (1.83 to 2.07) | 2.22 (1.74 to 2.37) | 2.04 (1.27 to 2.21) | 2.03 (1.77 to 2.08) | 2.93 |
| 5 | 1.92 (1.81 to 1.99) | 2.24 (2.07 to 2.29) | 2.39 (2.27 to 2.45) | 1.94 (1.79 to 1.97) | - | 3.32 |
| 6 | 2.05 (1.86 to 2.18) | 2.25 (2.12 to 2.41) | 2.42 (1.71 to 2.49) | 2.18 (1.52 to 2.3) | - | 3.61 |
| 7 | 1.87 (1.37 to 2.04) | 2.24 (1.49 to 2.53) | 2.46 (1.98 to 2.47) | 1.95 (1.81 to 2.06) | - | 3.67 |
| 8 | 1.8 (1.56 to 1.94) | 2.14 (1.89 to 2.56) | 1.86 (1.79 to 2.12) | 2.24 (1.3 to 2.35) | - | 3.03 |

- 2 processes: the smallest median is that of demand once; its range overlaps that of rows each, rows once and summa.
- 3 processes: the smallest median is that of demand once; it is faster than rows each; its range overlaps that of rows once and summa.
- 4 processes: the smallest median is that of demand once; its range overlaps that of rows each, rows once, summa and cannon.
- 5 processes: the smallest median is that of demand once; it is faster than rows each and summa; its range overlaps that of rows once.
- 6 processes: the smallest median is that of demand once; its range overlaps that of rows each, rows once and summa.
- 7 processes: the smallest median is that of demand once; its range overlaps that of rows each, rows once and summa.
- 8 processes: the smallest median is that of summa; its range overlaps that of rows each, rows once and demand once.
- rows once is faster than rows each with 5 processes; it is not with 2, 3, 4, 6, 7 and 8 processes.

## Where the time goes

| split | processes | perfect share | prepared again | slower cores | waiting for the slowest | moving data | total |
| --- | --- | --- | --- | --- | --- | --- | --- |
| rows each | 1 | 0.367 | 0.000 | -0.005 | 0.000 | 0.001 | 0.363 |
| rows each | 2 | 0.183 | 0.007 | 0.015 | 0.003 | 0.010 | 0.219 |
| rows each | 3 | 0.122 | 0.013 | 0.039 | 0.018 | 0.013 | 0.205 |
| rows each | 4 | 0.092 | 0.011 | 0.038 | 0.018 | 0.021 | 0.180 |
| rows each | 5 | 0.073 | 0.016 | 0.057 | 0.016 | 0.029 | 0.191 |
| rows each | 6 | 0.061 | 0.013 | 0.055 | 0.021 | 0.031 | 0.181 |
| rows each | 7 | 0.052 | 0.017 | 0.071 | 0.016 | 0.048 | 0.204 |
| rows each | 8 | 0.046 | 0.048 | 0.073 | 0.009 | 0.030 | 0.206 |
| rows once | 1 | 0.367 | 0.000 | 0.002 | 0.000 | 0.001 | 0.370 |
| rows once | 2 | 0.183 | 0.000 | 0.044 | 0.006 | 0.013 | 0.246 |
| rows once | 3 | 0.122 | 0.000 | 0.037 | 0.010 | 0.020 | 0.189 |
| rows once | 4 | 0.092 | 0.000 | 0.053 | 0.013 | 0.028 | 0.185 |
| rows once | 5 | 0.073 | 0.000 | 0.048 | 0.015 | 0.030 | 0.167 |
| rows once | 6 | 0.061 | 0.001 | 0.047 | 0.015 | 0.040 | 0.163 |
| rows once | 7 | 0.052 | 0.001 | 0.066 | 0.015 | 0.056 | 0.190 |
| rows once | 8 | 0.046 | 0.001 | 0.070 | 0.010 | 0.039 | 0.166 |
| demand once | 1 | 0.367 | 0.000 | -0.018 | 0.000 | 0.006 | 0.354 |
| demand once | 2 | 0.183 | 0.000 | 0.007 | 0.001 | 0.015 | 0.207 |
| demand once | 3 | 0.122 | 0.000 | 0.039 | 0.006 | 0.015 | 0.183 |
| demand once | 4 | 0.092 | 0.000 | 0.052 | 0.013 | 0.015 | 0.172 |
| demand once | 5 | 0.073 | 0.000 | 0.048 | 0.020 | 0.013 | 0.154 |
| demand once | 6 | 0.061 | 0.000 | 0.064 | 0.022 | 0.016 | 0.164 |
| demand once | 7 | 0.052 | 0.001 | 0.065 | 0.028 | 0.013 | 0.159 |
| demand once | 8 | 0.046 | 0.001 | 0.096 | 0.009 | 0.037 | 0.190 |
| summa | 2 | 0.183 | 0.007 | 0.031 | 0.001 | 0.017 | 0.240 |
| summa | 3 | 0.122 | 0.012 | 0.030 | 0.014 | 0.026 | 0.204 |
| summa | 4 | 0.092 | 0.009 | 0.053 | 0.011 | 0.035 | 0.199 |
| summa | 5 | 0.073 | 0.013 | 0.050 | 0.020 | 0.038 | 0.194 |
| summa | 6 | 0.061 | 0.014 | 0.052 | 0.016 | 0.039 | 0.182 |
| summa | 7 | 0.052 | 0.015 | 0.059 | 0.009 | 0.053 | 0.189 |
| summa | 8 | 0.046 | 0.012 | 0.067 | 0.013 | 0.054 | 0.192 |
| cannon | 4 | 0.092 | 0.007 | 0.048 | 0.011 | 0.028 | 0.185 |

Seconds, size 2048, means over 5 launches. The five parts add up to the total.

## The most this computer can give

| processes | busy: GFLOP/s per process | busy: sum | busy: ceiling | cached: GFLOP/s per process | cached: sum | cached: ceiling |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | 47.3 (39.9 to 48.9) | 47.3 (39.9 to 48.9) | 1 | 59.4 (47.8 to 61.1) | 59.4 (47.8 to 61.1) | 1 |
| 2 | 42.3 (35.1 to 47.9) | 84.7 (70.2 to 95.7) | 1.79 | 48.6 (36.9 to 50.7) | 97.1 (73.9 to 101) | 1.64 |
| 3 | 36.4 (34.6 to 42.8) | 109 (104 to 128) | 2.31 | 43.8 (40.2 to 45.1) | 131 (121 to 135) | 2.21 |
| 4 | 34.7 (31.7 to 36.7) | 139 (127 to 147) | 2.93 | 39.6 (31.7 to 41.1) | 158 (127 to 164) | 2.67 |
| 5 | 31.4 (30.4 to 35.1) | 157 (152 to 176) | 3.32 | 36.6 (35.7 to 44.2) | 183 (179 to 221) | 3.08 |
| 6 | 28.5 (26.3 to 29.6) | 171 (158 to 178) | 3.61 | 33.6 (30.9 to 34.8) | 202 (185 to 209) | 3.4 |
| 7 | 24.8 (24.3 to 25.8) | 174 (170 to 180) | 3.67 | 30.2 (30.1 to 31.8) | 212 (210 to 223) | 3.57 |
| 8 | 17.9 (15.6 to 21.1) | 143 (125 to 168) | 3.03 | 26.5 (23 to 27) | 212 (184 to 216) | 3.57 |

Multiplying only, all processes at the same time; busy: size 2048. Ceiling: the median sum divided by the median speed of one process alone.

## From which size on is it worth it

| size | 1 process, ms | rows, 4 processes, ms | demand, 4 processes, ms | summa, 4 processes, ms |
| --- | --- | --- | --- | --- |
| 32 | 0.00224 (0.00211 to 0.00234) | 0.0132 (0.0126 to 0.0137) | 0.011 (0.0108 to 0.012) | 0.0589 (0.058 to 0.0601) |
| 64 | 0.0117 (0.0117 to 0.0123) | 0.0388 (0.0378 to 0.0418) | 0.0264 (0.0263 to 0.0355) | 0.0904 (0.0873 to 0.0985) |
| 96 | 0.0366 (0.0362 to 0.0398) | 0.0702 (0.0676 to 0.0756) | 0.0543 (0.0501 to 0.0553) | 0.12 (0.117 to 0.146) |
| 128 | 0.0817 (0.0815 to 0.0873) | 0.119 (0.113 to 0.128) | 0.0985 (0.0907 to 0.105) | 0.169 (0.162 to 0.181) |
| 192 | 0.268 (0.268 to 0.284) | 0.267 (0.26 to 0.315) | 0.235 (0.224 to 0.345) | 0.31 (0.303 to 0.346) |
| 256 | 0.626 (0.625 to 0.656) | 0.579 (0.527 to 0.592) | 0.445 (0.442 to 0.493) | 0.637 (0.605 to 0.678) |
| 384 | 2.21 (2.14 to 2.77) | 1.73 (1.67 to 1.76) | 1.53 (1.43 to 1.98) | 1.91 (1.88 to 2.05) |
| 512 | 5.51 (5.38 to 6.52) | 4.27 (3.85 to 6.38) | 3.55 (3.41 to 5.53) | 4.35 (4.14 to 9.63) |
| 768 | 18.2 (18 to 18.7) | 11.6 (11.6 to 14.6) | 11.5 (11 to 11.9) | 13 (12.8 to 20.6) |
| 1024 | 44.1 (44.1 to 45.1) | 25.8 (21.7 to 27.2) | 27 (24.7 to 29.7) | 28.7 (23.1 to 30.3) |
| 1536 | 149 (145 to 151) | 75.9 (60.4 to 111) | 72.8 (71.3 to 91.4) | 83.3 (78.9 to 84.7) |
| 2048 | 367 (354 to 374) | 183 (177 to 200) | 165 (154 to 210) | 180 (166 to 287) |

- rows: faster than one process from size 768 on.
- demand: faster than one process from size 768 on.
- summa: faster than one process from size 1024 on.

## What moves

| split | processes | bytes | bytes by the formula | measured / n^2 | formula / n^2 |
| --- | --- | --- | --- | --- | --- |
| rows each | 1 | 0 | 0 | 0.0000 | 0.0000 |
| rows each | 4 | 4665600 | 4665600 | 4.5000 | 4.5000 |
| rows each | 9 | 10137600 | 10137600 | 9.7778 | 9.7778 |
| rows each | 16 | 17493120 | 17496000 | 16.8722 | 16.8750 |
| rows each | 25 | 26870400 | 26873856 | 25.9167 | 25.9200 |
| rows each | 36 | 38304000 | 38304000 | 36.9444 | 36.9444 |
| rows once | 1 | 0 | - | 0.0000 | - |
| rows once | 4 | 4734720 | - | 4.5667 | - |
| rows once | 9 | 10321920 | - | 9.9556 | - |
| rows once | 16 | 17838720 | - | 17.2056 | - |
| rows once | 25 | 27423360 | - | 26.4500 | - |
| rows once | 36 | 39110400 | - | 37.7222 | - |
| summa | 1 | 0 | 0 | 0.0000 | 0.0000 |
| summa | 4 | 4406400 | 4406400 | 4.2500 | 4.2500 |
| summa | 9 | 6912000 | 6912000 | 6.6667 | 6.6667 |
| summa | 16 | 9136800 | 9136800 | 8.8125 | 8.8125 |
| summa | 25 | 11280384 | 11280384 | 10.8800 | 10.8800 |
| summa | 36 | 13392000 | 13392000 | 12.9167 | 12.9167 |
| cannon | 1 | 0 | 0 | 0.0000 | 0.0000 |
| cannon | 4 | 5443200 | 5443200 | 5.2500 | 5.2500 |
| cannon | 9 | 8294400 | 8294400 | 8.0000 | 8.0000 |
| cannon | 16 | 10692000 | 10692000 | 10.3125 | 10.3125 |
| cannon | 25 | 12939264 | 12939264 | 12.4800 | 12.4800 |
| cannon | 36 | 15120000 | 15120000 | 14.5833 | 14.5833 |

Bytes that reached another process, size n = 360. rows once sends b in its prepared form, padded to whole panels; what it moves more than rows each is that padding. With 16 and 25 processes 360 rows do not divide evenly: process 0 keeps the larger share, so a little less moves than the formula says.

## What a word means

- **rows, demand, summa, cannon**: the ways to split the work (`src/`). **each**: every process
  prepares b for the packed kernel itself; **once**: process 0 prepares it and sends the result.
- **speed-up**: median seconds of one process divided by the seconds of the run.
- **perfect share**: the serial time divided by the number of processes p. **prepared again**: the
  mean time spent preparing b, minus the serial preparing time divided by p. **slower cores**: the
  mean time spent multiplying, minus the serial multiplying time divided by p. **waiting for the
  slowest**: the largest compute time of one process minus the mean one. **moving data**: the rest
  of the run.
- A job is called faster than another only if their ranges do not overlap.
