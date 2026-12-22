## 1. Arithmetic error vs float64 reference (same rc = 2.5)

| case | N | kernel_model max dF / rms F | kernel_model rel. PE err | plain float32 max dF / rms F | plain float32 rel. PE err |
|---|---|---|---|---|---|
| fcc500 | 500 | 4.93e-06 | 1.91e-07 | 1.47e-05 | 7.92e-08 |
| liquid500 | 500 | 2.66e-06 | 1.01e-07 | 1.56e-05 | 1.46e-08 |
| fcc4000 | 4000 | 4.52e-06 | 1.91e-07 | 4.76e-05 | 8.50e-08 |
| dilute | 256 | 5.26e-06 | 7.65e-08 | 5.65e-05 | 7.45e-08 |

## 2. Cutoff error on liquid500 (L = 8.550): rc = 2.5 vs rc = 4.265, both float64

| quantity | value |
|---|---|
| max dF / rms F (rc=2.5 vs long) | 5.32e-03 |
| rel. total PE err, shifted potentials | 1.25e-01 |
| rel. total PE err, unshifted (truncated) | 6.16e-02 |
| PE/atom: shifted rc=2.5 / unshifted rc=2.5 / unshifted long | -4.6941 / -5.1181 / -5.4539 |

## 3. Accumulator fractional bits (ACC_FRAC_BITS), kernel_model vs float64

| case | 16 bits: dF / PE | 20 bits: dF / PE | 24 bits: dF / PE | 28 bits: dF / PE |
|---|---|---|---|---|
| liquid500 | 6.8e-06 / 4.1e-05 | 2.9e-06 / 2.5e-06 | 2.7e-06 / 1.0e-07 | 2.7e-06 / 1.5e-08 |
| fcc4000 | 1.6e-05 / 3.6e-05 | 5.0e-06 / 2.3e-06 | 4.5e-06 / 1.9e-07 | 4.5e-06 / 9.3e-08 |

## 4. Coarse filter resolution (FILTER_SHIFT), fcc4000

| FILTER_SHIFT | unit L/2^k | thr | thr fits uint32 | filter operand bits | coarse passes/atom | extra pairs/atom | extra / exact | output bit-identical to shift 15 |
|---|---|---|---|---|---|---|---|---|
| 11 | 2^21 | 94007983945 | False | 21 | 51.950 | 0.000 | 4.81e-06 | True |
| 13 | 2^19 | 5875698146 | False | 19 | 51.952 | 0.002 | 3.37e-05 | True |
| 15 | 2^17 | 367280924 | True | 17 | 51.959 | 0.009 | 1.68e-04 | True |
| 17 | 2^15 | 22967508 | True | 15 | 51.982 | 0.032 | 6.11e-04 | True |
| 19 | 2^13 | 1438584 | True | 13 | 52.090 | 0.139 | 2.69e-03 | True |
| 21 | 2^11 | 90693 | True | 11 | 52.493 | 0.543 | 1.05e-02 | True |

