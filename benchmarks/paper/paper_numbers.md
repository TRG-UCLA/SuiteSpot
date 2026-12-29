
## H+V: objective relative to Shokrabadi et al. (their OpenCL runs, n <= 50), paired by n and seed

        method        scored_on  median_red_min  median_red_max  share_better  worst_pair_red  best_pair_red  pairs
        greedy        objective           7.066          48.771         0.822         -14.866         77.333     45
greedy-default        objective          13.779          53.797         0.867         -24.207         81.371     45
    coordinate        objective          25.780          64.452         0.933          -9.561         82.832     45
 multistart-64        objective          42.049          73.530         1.000          31.462         85.400     45
     anneal-64        objective          45.218          74.575         1.000          32.398         86.746     45
     opencl+CD        objective          22.697          63.914         1.000           1.594         79.196     45
opencl+CD-grid legacy_objective          11.144          57.429         1.000           0.000         75.486     45
        greedy legacy_objective           1.766          50.517         0.778         -29.717         75.761     45
    coordinate legacy_objective          21.742          71.563         0.956         -10.690         83.335     45
     anneal-64 legacy_objective          43.392          77.605         1.000          28.221         86.723     45
 multistart-64 legacy_objective          38.398          78.612         1.000          23.676         85.617     45

Median reduction (%) by n (pairs at n = 50: five):
    greedy  greedy-default  coordinate  multistart-64  anneal-64  opencl+CD  opencl+CD-grid (their obj.)  pairs
n                                                                                                              
5      7.1            13.8        25.8           42.0       45.2       22.7                         17.9     10
10    12.3            25.0        30.3           56.4       58.6       33.5                         11.1     10
20    34.0            37.8        46.2           62.8       66.6       46.2                         35.9     10
30    47.4            47.6        61.9           72.7       74.6       59.3                         51.3     10
50    48.8            53.8        64.5           73.5       73.4       63.9                         57.4      5

CD on their grid from their suites, their objective: lower (by more than 1e-6 of it) in 44 of 45 suites, unchanged in 1; reduction up to 75.5%
greedy: lower f than their suite in 37 of 45 pairs
coordinate: lower f than their suite in 42 of 45 pairs
anneal-64: lower f than their suite in 45 of 45 pairs

n = 150 (one run of the original code):
 seed  objective  legacy_objective  feasible  band_violating_records     seconds
    0    7.16536         10.462878     False                      27 3924.878614
                f_median   f_min   f_max  feasible  band_viol_max
method                                                           
anneal-64         1.3143  1.3129  1.3158       1.0              0
coordinate        1.3325  1.3227  1.3542       1.0              0
greedy            1.7695  1.6463  1.8995       1.0              0
greedy-default    1.4087  1.3653  1.4416       1.0              0
multistart-64     1.3222  1.3174  1.3266       1.0              0
opencl            7.1654  7.1654  7.1654       0.0             27
reference         1.3121  1.3121  1.3121       1.0              0

## H+V: median objective by n

method  anneal-64  coordinate  greedy  greedy-default  multistart-64  opencl  opencl+CD  opencl+CD-grid  reference
n                                                                                                                 
5          2.2981      3.3456  3.9515          3.7830         2.4697  4.2538     3.4939          3.5531     2.1999
10         0.6510      1.1080  1.3971          1.2213         0.6839  1.5846     1.0908          1.3040     0.5599
20         0.2416      0.3700  0.4766          0.4320         0.2593  0.7120     0.3535          0.4501     0.1994
30         0.1634      0.2318  0.3139          0.3197         0.1727  0.6265     0.2458          0.3164     0.1335
50         0.1269      0.1642  0.2341          0.2093         0.1339  0.4890     0.1701          0.2495     0.1090
75         0.1609      0.1940  0.2727          0.2587         0.1714     NaN        NaN             NaN     0.1485
100        0.2836      0.3166  0.4122          0.3705         0.2929     NaN        NaN             NaN     0.2728
150        1.3143      1.3325  1.7695          1.4087         1.3222  7.1654        NaN             NaN     1.3121

Median objective above the best known (%):
     greedy  greedy-default  coordinate  multistart-64  anneal-64  opencl
n                                                                        
5      79.6            72.0        52.1           12.3        4.5    93.4
10    149.5           118.1        97.9           22.1       16.3   183.0
20    138.9           116.6        85.5           30.0       21.1   257.0
30    135.1           139.4        73.6           29.4       22.4   369.3
50    114.8            92.1        50.7           22.9       16.5   348.8
75     83.6            74.2        30.7           15.4        8.4     NaN
100    51.1            35.8        16.0            7.3        3.9     NaN
150    34.9             7.4         1.6            0.8        0.2   446.1

Shokrabadi et al., range over seeds above the best known (%):
       min    max  size
n                      
5     60.0  157.0    10
10   116.0  251.0    10
20   143.0  322.0    10
30   256.0  853.0    10
50   289.0  530.0     5
150  446.0  446.0     1

## H+V: feasibility

                runs  infeasible  max_band_viol  max_per_event
method                                                        
anneal-64         80           0              0              5
coordinate        80           0              0              5
greedy            80           0              0              5
greedy-default    80           0              0              5
multistart-64     80           0              0              5
opencl            46           1             27              5
opencl+CD         45           0              0              5
opencl+CD-grid    45           0              0              5
reference          8           0              0              5

pool size and largest feasible suite: [{'n': 10, 'pool': 561, 'max_feasible': 157}, {'n': 100, 'pool': 561, 'max_feasible': 157}, {'n': 150, 'pool': 561, 'max_feasible': 157}, {'n': 20, 'pool': 561, 'max_feasible': 157}, {'n': 30, 'pool': 561, 'max_feasible': 157}, {'n': 5, 'pool': 561, 'max_feasible': 157}, {'n': 50, 'pool': 561, 'max_feasible': 157}, {'n': 75, 'pool': 561, 'max_feasible': 157}]

## H+V: held-out metrics (median over seeds) at n = 30 and 50


n = 30
            covariance_rmse  correlation_rmse  mean_ks_distance  mean_abs_skewness  scale_factor_median  scale_factor_max  n_events  mean_rmse_H  std_rmse_H  mean_rmse_V  std_rmse_V
method                                                                                                                                                                               
anneal-64             0.085             0.231             0.128              0.165                2.678               5.0      15.0        0.051       0.028        0.016       0.007
coordinate            0.089             0.244             0.127              0.169                2.373               5.0      15.5        0.061       0.034        0.019       0.009
opencl                0.091             0.243             0.146              0.206                2.575               5.0      15.0        0.093       0.041        0.032       0.017
reference             0.090             0.242             0.120              0.141                2.845               5.0      14.0        0.042       0.023        0.017       0.006

n = 50
            covariance_rmse  correlation_rmse  mean_ks_distance  mean_abs_skewness  scale_factor_median  scale_factor_max  n_events  mean_rmse_H  std_rmse_H  mean_rmse_V  std_rmse_V
method                                                                                                                                                                               
anneal-64             0.078             0.213             0.111              0.130                2.832               5.0      19.0        0.049       0.022        0.015       0.005
coordinate            0.077             0.212             0.112              0.114                2.746               5.0      21.0        0.055       0.024        0.017       0.006
opencl                0.076             0.201             0.131              0.179                2.600               5.0      19.0        0.084       0.042        0.029       0.014
reference             0.085             0.235             0.112              0.107                2.633               5.0      18.0        0.047       0.018        0.014       0.004

Medians by n, n <= 50:
       correlation_rmse                   covariance_rmse                   mean_abs_skewness                   mean_ks_distance                  
method        anneal-64 coordinate opencl       anneal-64 coordinate opencl         anneal-64 coordinate opencl        anneal-64 coordinate opencl
n                                                                                                                                                 
5                 0.373      0.353  0.377           0.143      0.141  0.142             0.469      0.475  0.523            0.256      0.275  0.287
10                0.277      0.261  0.274           0.106      0.096  0.103             0.285      0.291  0.297            0.191      0.193  0.207
20                0.247      0.237  0.230           0.091      0.087  0.084             0.192      0.176  0.243            0.146      0.148  0.163
30                0.231      0.244  0.243           0.085      0.089  0.091             0.165      0.169  0.206            0.128      0.127  0.146
50                0.213      0.212  0.201           0.078      0.077  0.076             0.130      0.114  0.179            0.111      0.112  0.131
coordinate against their suites, by n: covariance error differs by at most 0.007, correlation error by at most 0.024; KS distance lower at 5 of 5 sizes, skewness lower at 5 of 5
anneal-64 against their suites, by n: covariance error differs by at most 0.007, correlation error by at most 0.017; KS distance lower at 5 of 5 sizes, skewness lower at 5 of 5

## H+V: wall-clock time (median of seeds; each SuiteSpot run the median of three warm calls)

method  anneal-64  coordinate  greedy  greedy-default  multistart-64  reference
n                                                                              
5          0.0770      0.0123  0.0130          0.0068         0.0527     3.0522
10         0.1354      0.0150  0.0132          0.0086         0.0830     4.1450
20         0.2766      0.0229  0.0144          0.0128         0.1476     6.6503
30         0.4618      0.0425  0.0160          0.0162         0.2637     9.3626
50         0.8688      0.0472  0.0172          0.0157         0.5972    15.1355
75         1.2879      0.0929  0.0207          0.0224         1.0501    20.9165
100        1.5010      0.0945  0.0227          0.0289         1.2833    26.4573
150        1.8222      0.1984  0.0280          0.0410         2.6038    35.8475

IQR / median of time, per method (max over n):
method
anneal-64         0.13
coordinate        0.44
greedy            0.10
greedy-default    0.14
multistart-64     0.29
reference         0.00

First call in the process (compiled kernels read from the cache on disk; for a first call that compiles, see Methods), median over seeds:
method  anneal-64  coordinate  greedy  greedy-default  multistart-64
n                                                                   
5           0.077       0.013   0.013           0.007          0.056
10          0.136       0.015   0.014           0.009          0.082
20          0.277       0.023   0.015           0.013          0.149
30          0.460       0.043   0.016           0.016          0.264
50          0.884       0.048   0.018           0.016          0.605
75          1.287       0.093   0.021           0.023          1.053
100         1.517       0.095   0.023           0.029          1.285
150         1.827       0.199   0.028           0.041          2.603

OpenCL (original code) runs: {5: 10, 10: 10, 20: 10, 30: 10, 50: 5, 150: 1}
OpenCL median seconds: {5: 130.4, 10: 257.6, 20: 513.9, 30: 768.8, 50: 1289.9, 150: 3924.9}  per record: {5: 26.08, 10: 25.76, 20: 25.7, 30: 25.63, 50: 25.8, 150: 26.17}
OpenCL range by n: {5: {'min': 129.5, 'max': 130.9}, 10: {'min': 256.0, 'max': 258.3}, 20: {'min': 509.2, 'max': 518.0}, 30: {'min': 763.7, 'max': 771.2}, 50: {'min': 1284.5, 'max': 1293.2}, 150: {'min': 3924.9, 'max': 3924.9}}
straight-line fit 26.05 s per record + -6.34 s; max |residual| 23.2 s
Speed-up over the OpenCL code at measured n (OpenCL median / SuiteSpot median):
        greedy  greedy-default  coordinate  multistart-64  anneal-64
n_gm                                                                
5      10069.0         19150.0     10624.0         2473.0     1693.0
10     19541.0         29838.0     17188.0         3104.0     1903.0
20     35800.0         40009.0     22472.0         3482.0     1858.0
30     48163.0         47505.0     18104.0         2916.0     1665.0
50     74933.0         82352.0     27319.0         2160.0     1485.0
150   140123.0         95770.0     19779.0         1507.0     2154.0

## Methods: greedy (settings of Shokrabadi et al.: classical start, their grid of scale factors) against their OpenCL notebook

Times in s (OpenCL: median of its runs; greedy repeated: median of seeds, each the median of three calls from the pool;
greedy first: one call in a new process with no compile cache, compilation included); f ratio: greedy / their suite, paired.
       opencl_s  greedy_repeated_s  greedy_first_s  ratio_repeated  ratio_first  f_ratio_median  f_lower_share
n_gm                                                                                                          
5      130.4244             0.0130          0.6911      10069.0933     188.7334          0.9293            0.7
10     257.5959             0.0132          0.6656      19540.8555     387.0164          0.8769            0.6
20     513.9108             0.0144          0.7154      35799.5741     718.3469          0.6596            0.9
30     768.7574             0.0160          0.7081      48163.3075    1085.7256          0.5259            1.0
50    1289.9438             0.0172          0.7367      74932.7287    1750.8605          0.5123            1.0
150   3924.8786             0.0280          0.7491     140123.2262    5239.4424             NaN            NaN
pairs with lower f than their suite: 37 of 45; f ratio over all pairs: median 0.670, min 0.227, max 1.149

## Methods: the three methods side by side (H+V, banded pool; package defaults except 'greedy' = settings of Shokrabadi et al.)

Median objective above the best known (%), by n:
     greedy  greedy-default  coordinate  anneal-64
n                                                 
5      80.0            72.0        52.0        4.0
10    150.0           118.0        98.0       16.0
20    139.0           117.0        86.0       21.0
30    135.0           139.0        74.0       22.0
50    115.0            92.0        51.0       16.0
75     84.0            74.0        31.0        8.0
100    51.0            36.0        16.0        4.0
150    35.0             7.0         2.0        0.0

Range of that over n: {'greedy': (35, 150), 'greedy-default': (7, 139), 'coordinate': (2, 98), 'anneal-64': (0, 22)}

GPU, repeated call from the pool (s), median over ten seeds:
method  greedy  greedy-default  coordinate  anneal-64
n                                                    
5       0.0130          0.0068      0.0123     0.0770
10      0.0132          0.0086      0.0150     0.1354
20      0.0144          0.0128      0.0229     0.2766
30      0.0160          0.0162      0.0425     0.4618
50      0.0172          0.0157      0.0472     0.8688
75      0.0207          0.0224      0.0929     1.2879
100     0.0227          0.0289      0.0945     1.5010
150     0.0280          0.0410      0.1984     1.8222

GPU, first call in a new process with no compile cache (s):
method  greedy  greedy-default  coordinate  anneal-64
n                                                    
5         0.69            0.72        1.19       3.43
10        0.67            0.76        1.24       3.60
20        0.72            0.81        1.28       3.81
30        0.71            0.81        1.25       3.88
50        0.74            0.83        1.27       4.29
75        0.76            0.80        1.26       4.62
100       0.76            0.82        1.34       5.00
150       0.75            0.81        1.55       5.38

CPU, repeated call from the pool (s), median over three seeds:
method  greedy  greedy-default  coordinate  anneal-64
n                                                    
5        0.023           0.032       0.069      3.051
10       0.034           0.058       0.075      5.773
20       0.066           0.096       0.131     12.486
30       0.077           0.114       0.254     19.952
50       0.087           0.252       1.167     34.208
75       0.093           0.298       1.104     56.685
100      0.106           0.421       1.504     67.103
150      0.133           0.671       3.072     91.255

CPU / GPU time ratio:
method  greedy  greedy-default  coordinate  anneal-64
n                                                    
5          1.8             4.7         5.6       39.6
10         2.6             6.7         5.0       42.6
20         4.6             7.5         5.7       45.1
30         4.8             7.1         6.0       43.2
50         5.0            16.1        24.7       39.4
75         4.5            13.3        11.9       44.0
100        4.7            14.6        15.9       44.7
150        4.7            16.4        15.5       50.1
coordinate / greedy-default time, GPU, by n: {5: 1.8, 10: 1.7, 20: 1.8, 30: 2.6, 50: 3.0, 75: 4.1, 100: 3.3, 150: 4.8}  range 1.7 to 4.8
anneal-64 / coordinate time, GPU, by n: {5: 6.0, 10: 9.0, 20: 12.0, 30: 11.0, 50: 18.0, 75: 14.0, 100: 16.0, 150: 9.0}
coordinate / greedy-default time, CPU, by n: {5: 2.1, 10: 1.3, 20: 1.4, 30: 2.2, 50: 4.6, 75: 3.7, 100: 3.6, 150: 4.6}  range 1.3 to 4.6
anneal-64 / coordinate time, CPU, by n: {5: 44.0, 10: 77.0, 20: 95.0, 30: 79.0, 50: 29.0, 75: 51.0, 100: 45.0, 150: 30.0}

CPU, annealed Gibbs sampling, seconds by seed (three seeds):
n     5    10    20    30    50    75    100   150
seed                                              
0     3.1  6.0  12.3  19.8  34.2  57.4  68.5  89.8
1     3.0  5.8  12.8  20.0  35.4  56.7  67.1  94.4
2     3.1  5.7  12.5  21.0  33.0  54.5  66.9  91.3
CPU, objective by seed against the GPU run of the same seed (annealed Gibbs sampling), max |relative difference|: 5.51e-02
coordinate lower f than greedy: 74 of 80 runs; median ratio 0.755
coordinate lower f than greedy-default: 76 of 80 runs; median ratio 0.853
anneal-64 lower f than coordinate: 80 of 80 runs; median ratio 0.758
anneal-64 lower f than greedy-default: 80 of 80 runs; median ratio 0.610
anneal-64 lower f than greedy: 79 of 80 runs; median ratio 0.575
greedy-default lower f than greedy: 62 of 80 runs; median ratio 0.890

CS_Selection problem (T* = 1 s, n = 30), three seeds: median seconds and objective
               objective         seconds        
backend              cpu     gpu     cpu     gpu
method                                          
greedy            0.0389  0.0389  0.0086  0.0089
greedy-default    0.0370  0.0370  0.0060  0.0051
coordinate        0.0358  0.0358  0.0089  0.0063
anneal-64         0.0207  0.0207  0.3694  0.0817
first call, no compile cache (s): {'greedy': 0.98, 'greedy-default': 0.93, 'coordinate': 0.9, 'anneal-64': 2.32}

Same runs as the hv rows above at n = 30 (methods files; GPU and CPU):
               objective          seconds        
backend              cpu     gpu      cpu     gpu
method                                           
greedy            0.3268  0.3268   0.0766  0.0153
greedy-default    0.3225  0.3224   0.1144  0.0161
coordinate        0.2599  0.2284   0.2541  0.0350
anneal-64         0.1616  0.1616  19.9517  0.4694

## CS: SuiteSpot against the original CS_Selection (MATLAB), paired by T*, n, seed

    method  median_red    q25    q75  share_better  worst_pair_red  best_pair_red  pairs  time_ratio_median  time_ratio_cell_min  time_ratio_cell_max
coordinate      29.289 15.189 39.508         0.892         -54.416         64.485    120              0.038                0.031                0.047
 anneal-64      54.662 49.442 61.594         1.000          34.744         76.297    120              0.437                0.273                0.589

Median reduction (%) by (T*, n):
           coordinate  anneal-64
t_star n                        
0.2    10        30.7       59.8
       20        18.9       48.7
       30        26.9       49.9
       40        24.6       48.4
1.0    10        20.3       57.1
       20        21.2       55.8
       30        35.1       56.1
       40        24.8       48.3
3.0    10        44.4       65.6
       20        39.1       61.9
       30        39.1       56.9
       40        35.0       54.9

Best known relative to the CS_Selection median: min 0.280 max 0.416

Median objective by method: {'anneal-64': 0.0208, 'coordinate': 0.0343, 'cs-selection-matlab': 0.048, 'greedy': 0.04, 'greedy-default': 0.0374, 'reference': 0.016}

Wall-clock time (s), median over T*, n and seeds; and range of medians by (T*, n):
                     median  min_med  max_med
method                                       
anneal-64             0.070    0.030    0.116
coordinate            0.006    0.004    0.008
cs-selection-matlab   0.160    0.084    0.240
greedy                0.009    0.007    0.010
greedy-default        0.005    0.004    0.006
reference             2.725    1.728    3.950

CS_Selection without its progress bar (same suites): median by (T*, n) 0.043 to 0.177 s
  coordinate / CS_Selection without progress bar, by (T*, n): 0.04 to 0.09
  anneal-64 / CS_Selection without progress bar, by (T*, n): 0.61 to 0.87

CS_Selection at T* = 1 s, n = 30: median f 0.0463, median time 0.183 s, without progress bar 0.128 s
  greedy-default on the CPU: 0.0060 s; CS_Selection / that: 30.4 as distributed, 21.2 without progress bar
  coordinate on the CPU: 0.0089 s; CS_Selection / that: 20.7 as distributed, 14.4 without progress bar
  anneal-64 on the CPU: 0.3694 s; CS_Selection / that: 0.5 as distributed, 0.3 without progress bar

feasible: {'anneal-64': 1.0, 'coordinate': 1.0, 'cs-selection-matlab': 1.0, 'greedy': 1.0, 'greedy-default': 1.0, 'reference': 1.0}

Held-out metrics (median over T*, n, seeds):
                     covariance_rmse  correlation_rmse  mean_ks_distance  mean_abs_skewness  scale_factor_max  n_events
method                                                                                                                 
anneal-64                      0.053             0.202             0.132              0.456             4.896      25.0
coordinate                     0.048             0.184             0.130              0.394             4.888      25.0
cs-selection-matlab            0.057             0.197             0.130              0.389             4.896      25.0
greedy                         0.050             0.189             0.134              0.410             4.896      25.0
greedy-default                 0.050             0.183             0.132              0.390             4.896      25.0
reference                      0.057             0.211             0.129              0.448             4.896      25.0

Correlation RMSE by T* (median):
method  anneal-64  coordinate  cs-selection-matlab  greedy  greedy-default  reference
t_star                                                                               
0.2         0.155       0.152                0.157   0.149           0.152      0.184
1.0         0.265       0.209                0.240   0.210           0.210      0.234
3.0         0.196       0.188                0.203   0.198           0.190      0.198

Correlation yardstick (ideal random samples from the target):
problem  t_star   n  covariance_rmse  correlation_rmse
     hv     NaN   5            0.181             0.409
     hv     NaN  10            0.129             0.264
     hv     NaN  20            0.090             0.177
     hv     NaN  30            0.073             0.144
     hv     NaN  50            0.057             0.110
     hv     NaN  75            0.047             0.089
     hv     NaN 100            0.040             0.078
     hv     NaN 150            0.033             0.063
     cs     0.2  10            0.103             0.265
     cs     0.2  20            0.072             0.179
     cs     0.2  30            0.060             0.145
     cs     0.2  40            0.051             0.125
     cs     1.0  10            0.089             0.276
     cs     1.0  20            0.063             0.186
     cs     1.0  30            0.052             0.149
     cs     1.0  40            0.045             0.128
     cs     3.0  10            0.092             0.272
     cs     3.0  20            0.063             0.184
     cs     3.0  30            0.052             0.148
     cs     3.0  40            0.045             0.127
range of the correlation error of random samples by problem: {'cs': {'min': 0.125, 'max': 0.276, 'size': 12}, 'hv': {'min': 0.063, 'max': 0.409, 'size': 8}}

## Quality against time (median over seeds)

                               seconds  objective  feasible
case           budget                                      
cs-matlab-T1.0 anneal-128x20    0.1531     0.0190       1.0
               anneal-128x5     0.0611     0.0216       1.0
               anneal-128x60    0.4311     0.0161       1.0
               anneal-32x20     0.0412     0.0196       1.0
               anneal-32x5      0.0183     0.0216       1.0
               anneal-32x60     0.1111     0.0171       1.0
               anneal-512x20    0.5889     0.0175       1.0
               anneal-512x5     0.2285     0.0177       1.0
               anneal-512x60    1.7072     0.0151       1.0
               anneal-8x20      0.0225     0.0233       1.0
               anneal-8x5       0.0109     0.0253       1.0
               anneal-8x60      0.0563     0.0188       1.0
               coordinate       0.0059     0.0312       1.0
               multistart-128   0.0535     0.0235       1.0
               multistart-32    0.0177     0.0235       1.0
               multistart-512   0.2052     0.0212       1.0
               multistart-8     0.0107     0.0284       1.0
hv             anneal-128x20    1.7135     0.1223       1.0
               anneal-128x5     1.1378     0.1295       1.0
               anneal-128x60    3.3383     0.1143       1.0
               anneal-32x20     0.4433     0.1265       1.0
               anneal-32x5      0.3451     0.1419       1.0
               anneal-32x60     0.8545     0.1187       1.0
               anneal-512x20    6.9700     0.1162       1.0
               anneal-512x5     4.8303     0.1246       1.0
               anneal-512x60   13.2687     0.1098       1.0
               anneal-8x20      0.1828     0.1355       1.0
               anneal-8x5       0.1089     0.1458       1.0
               anneal-8x60      0.3357     0.1261       1.0
               coordinate       0.0576     0.1656       1.0
               multistart-128   1.1634     0.1294       1.0
               multistart-32    0.3024     0.1461       1.0
               multistart-512   4.6690     0.1255       1.0
               multistart-8     0.1232     0.1511       1.0

## Batch of conditional spectra (n = 30)

  S              method  seconds  cold_seconds  mean_objective
  1  batched-coordinate   0.0119        0.5463          0.0277
  1     loop-coordinate   0.0112           NaN          0.0277
  1 loop-baker-lee-2018   0.0719           NaN          0.0412
  4  batched-coordinate   0.0207        0.1407          0.0301
  4     loop-coordinate   0.0377           NaN          0.0301
  4 loop-baker-lee-2018   0.2664           NaN          0.0393
 16  batched-coordinate   0.0594        0.1996          0.0269
 16     loop-coordinate   0.1422           NaN          0.0269
 16 loop-baker-lee-2018   1.0735           NaN          0.0355
 64  batched-coordinate   0.2214        0.4604          0.0327
 64     loop-coordinate   0.5366           NaN          0.0327
 64 loop-baker-lee-2018   4.3084           NaN          0.0433
256  batched-coordinate   0.9759        1.2116          0.0370
256     loop-coordinate   2.1572           NaN          0.0370
256 loop-baker-lee-2018  17.3441           NaN          0.0456

## Grid of conditional spectra (4 periods x 8 epsilons x 4 site classes x 2 magnitudes, n = 30)

backend                cpu                                gpu                
method  batched-coordinate loop-coordinate batched-coordinate loop-coordinate
S                                                                            
16                   0.080           0.151              0.056           0.115
64                   1.278           0.502              0.209           0.422
128                  2.558           1.164              0.425           0.860
256                  4.737           2.388              0.935           1.721

looped / batched time:
  cpu: {16: 1.89, 64: 0.39, 128: 0.46, 256: 0.5}
  gpu: {16: 2.05, 64: 2.02, 128: 2.02, 256: 1.84}
CPU / GPU time, batched: {16: 1.43, 64: 6.11, 128: 6.02, 256: 5.07}
CPU / GPU time, looped: {16: 1.32, 64: 1.19, 128: 1.35, 256: 1.39}
GPU batched against CPU looped: {16: 2.71, 64: 2.4, 128: 2.74, 256: 2.55}
first call of the batched program (s), compilation included:
backend   cpu   gpu
S                  
16       0.60  1.16
64       4.63  1.61
128      3.46  3.34
256      5.97  4.30
peak device memory of the process (GiB), GPU: {16: 0.26, 64: 0.26, 128: 0.26, 256: 0.3}

cpu: 256 target sets; objective mean 0.0747, median 0.0302, max 2.893; feasible 256; pool 81 to 1286 (median 744)
  above 0.2: 14; their epsilon 2.4 to 2.8, pool 81 to 343; by V_S30: {260.0: 10, 400.0: 3, 760.0: 1}
  the others: pool 202 to 1286; median objective by epsilon:
   {0.0: 0.022, 0.4: 0.023, 0.8: 0.025, 1.2: 0.03, 1.6: 0.037, 2.0: 0.049, 2.4: 0.069, 2.8: 0.106}
   worst: {'t_star': 2.0, 'eps': 2.8, 'vs30': 260.0, 'mag': 7.0, 'pool': 81, 'objective': 2.8930130964282124}

gpu: 256 target sets; objective mean 0.0747, median 0.0302, max 2.893; feasible 256; pool 81 to 1286 (median 744)
  above 0.2: 14; their epsilon 2.4 to 2.8, pool 81 to 343; by V_S30: {260.0: 10, 400.0: 3, 760.0: 1}
  the others: pool 202 to 1286; median objective by epsilon:
   {0.0: 0.022, 0.4: 0.023, 0.8: 0.025, 1.2: 0.03, 1.6: 0.037, 2.0: 0.049, 2.4: 0.069, 2.8: 0.106}
   worst: {'t_star': 2.0, 'eps': 2.8, 'vs30': 260.0, 'mag': 7.0, 'pool': 81, 'objective': 2.8930130964282124}
CPU against GPU objective by target set: max |relative difference| 0.00e+00

## Whole database as the pool (band off), n = 30: time and peak device memory

backend     method  factor  n_records   pool  weight_corr blocks status  seconds  cold_seconds  objective  peak_GiB
    cpu     anneal       1      21539  20936          0.0   auto     ok 1074.238      1080.511      0.121       NaN
    cpu coordinate       1      21539  20936          0.0   auto     ok    5.360         5.969      0.155       NaN
    cpu coordinate       1      21539  20936          1.0   auto     ok  266.132       262.091      0.154       NaN
    gpu     anneal       1      21539  20936          0.0   auto     ok    9.891        14.508      0.121     0.332
    gpu     anneal       1      21539  20936          1.0   auto     ok   99.344       104.157      0.125     0.362
    gpu     anneal       1      21539  20936          1.0    off     ok  119.326       124.979      0.125     2.018
    gpu     anneal       4      86156  83744          0.0   auto     ok   42.778        48.944      0.092     0.298
    gpu     anneal       4      86156  83744          1.0   auto     ok  425.883       431.130      0.099     0.566
    gpu coordinate       1      21539  20936          0.0   auto     ok    0.095         0.993      0.155     0.270
    gpu coordinate       1      21539  20936          1.0   auto     ok    0.836         1.810      0.154     0.359
    gpu coordinate       4      86156  83744          0.0   auto     ok    0.284         1.161      0.184     0.267
    gpu coordinate       4      86156  83744          1.0   auto     ok    2.402         3.640      0.173     0.566
    gpu coordinate       8     172312 167488          0.0   auto     ok    0.863         1.716      0.123     0.281
    gpu coordinate       8     172312 167488          1.0   auto     ok    3.736         5.194      0.180     1.131

CPU / GPU time:
method      factor  weight_corr
anneal      1       0.0            108.6
coordinate  1       0.0             56.5
                    1.0            318.3

## Repeated runs: the same searches in two processes on each device (H+V, 10 seeds)

cpu: run cpu_b against run cpu_a
                seeds  other_suite  max_rel_diff
n   method                                      
30  anneal         10            0      0.00e+00
    coordinate     10            0      0.00e+00
    greedy         10            0      0.00e+00
100 anneal         10            0      0.00e+00
    coordinate     10            0      0.00e+00
    greedy         10            0      0.00e+00

gpu: run gpu_b against run gpu_a
                seeds  other_suite  max_rel_diff
n   method                                      
30  anneal         10            0      0.00e+00
    coordinate     10            0      0.00e+00
    greedy         10            0      0.00e+00
100 anneal         10            0      0.00e+00
    coordinate     10            0      0.00e+00
    greedy         10            0      0.00e+00

gpu: run gpu_nc_a against run gpu_a
                seeds  other_suite  max_rel_diff
n   method                                      
30  anneal         10            0      0.00e+00
    coordinate     10            0      0.00e+00
    greedy         10            0      0.00e+00
100 anneal         10            0      0.00e+00
    coordinate     10            0      0.00e+00
    greedy         10            0      0.00e+00

gpu: run gpu_nc_b against run gpu_a
                seeds  other_suite  max_rel_diff
n   method                                      
30  anneal         10            0      9.22e-10
    coordinate     10            0      8.80e-10
    greedy         10            0      0.00e+00
100 anneal         10            0      0.00e+00
    coordinate     10            9      4.32e-02
    greedy         10            0      0.00e+00


## Database size (replicated NGA-West2, band off)

n_records                       21539   43078   86156   172312
backend method             n                                  
cpu     coordinate         10    0.925   4.649     NaN     NaN
                           30    5.368  16.290     NaN     NaN
                           100  46.385  81.357     NaN     NaN
        greedy             10    0.346   0.538     NaN     NaN
                           30    0.558   1.020     NaN     NaN
                           100   1.405   2.737     NaN     NaN
        greedy-default     10    0.963   2.005     NaN     NaN
                           30    2.717   5.633     NaN     NaN
                           100   8.339  18.169     NaN     NaN
gpu     coordinate         10    0.022   0.069   0.105   0.192
                           30    0.093   0.211   0.335   0.629
                           100   0.678   1.156   2.328   6.677
        greedy             10    0.036   0.047   0.083   0.161
                           30    0.068   0.112   0.214   0.411
                           100   0.178   0.339   0.641   1.301
        greedy-default     10    0.025   0.034   0.061   0.118
                           30    0.053   0.087   0.156   0.308
                           100   0.142   0.263   0.503   1.002
        legacy-accelerated 10    0.122   0.133   0.151     NaN
                           30    0.318   0.337   0.379     NaN
                           100   0.953   0.995   1.169     NaN

CPU / GPU time (medians), by method, n and database size:
n_records           21539  43078
method         n                
coordinate     10    42.1   67.9
               30    57.7   77.4
               100   68.4   70.4
greedy         10     9.7   11.5
               30     8.1    9.1
               100    7.9    8.1
greedy-default 10    38.8   58.3
               30    51.6   64.7
               100   58.7   69.2

Median objective (whole database as the pool):
n_records                       21539   43078   86156   172312
backend method             n                                  
cpu     coordinate         10   1.3506  0.8377     NaN     NaN
                           30   0.1776  0.1551     NaN     NaN
                           100  0.1414  0.0620     NaN     NaN
        greedy             10   1.1648  1.0181     NaN     NaN
                           30   0.2762  0.2989     NaN     NaN
                           100  0.1783  0.0784     NaN     NaN
        greedy-default     10   1.5833  1.4806     NaN     NaN
                           30   0.2511  0.1953     NaN     NaN
                           100  0.1819  0.0873     NaN     NaN
gpu     coordinate         10   1.3506  0.8377  1.1152  1.0820
                           30   0.1776  0.1551  0.1088  0.1230
                           100  0.1414  0.0640  0.0444  0.0311
        greedy             10   1.1648  1.0181  0.9653  1.0357
                           30   0.2762  0.2989  0.2155  0.1706
                           100  0.1783  0.0784  0.0616  0.0462
        greedy-default     10   1.5837  1.4805  1.3743  1.4319
                           30   0.2511  0.1953  0.1839  0.1692
                           100  0.1819  0.0872  0.0578  0.0446
        legacy-accelerated 10   1.9645  1.3843  1.3548     NaN
                           30   0.4745  0.5457  0.4994     NaN
                           100  0.7590  0.3778  0.3627     NaN

greedy / coordinate objective, paired by run: min 0.65, median 1.25, max 2.29, greedy lower in 12 of 54
coordinate / greedy time, median by backend, n and database size:
n_records    21539   43078   86156   172312
backend n                                  
cpu     10      2.7     8.5     NaN     NaN
        30      9.7    16.1     NaN     NaN
        100    32.8    29.7     NaN     NaN
gpu     10      0.6     1.5     1.3     1.2
        30      1.3     1.9     1.6     1.5
        100     3.9     3.4     3.6     5.1

greedy-default / coordinate objective, paired by run: min 0.97, median 1.32, max 1.89, greedy-default lower in 4 of 54
coordinate / greedy-default time, median by backend, n and database size:
n_records    21539   43078   86156   172312
backend n                                  
cpu     10      0.9     2.3     NaN     NaN
        30      2.0     2.9     NaN     NaN
        100     5.5     4.5     NaN     NaN
gpu     10      0.9     2.0     1.7     1.6
        30      1.8     2.4     2.2     2.0
        100     4.8     4.4     4.6     6.7

## Joint scale step on and off (10 seeds)

                  iterations         objective          seconds         objective  seconds
joint_scales           False    True     False    True    False    True  change_%  speedup
method        n                                                                           
anneal-64     30       600.0   600.0    0.1634  0.1634   5.9799  0.4632   -0.0044  12.9094
              50      1000.0  1000.0    0.1252  0.1269  10.2608  0.8701    1.3805  11.7930
              100     2000.0  2000.0    0.2831  0.2836   4.6194  1.5042    0.1659   3.0709
coordinate    30       147.5     5.0    0.2341  0.2318   0.5594  0.0423   -0.9843  13.2265
              50       113.0     5.0    0.1557  0.1642   0.6889  0.0478    5.4375  14.4002
              100       28.5     5.5    0.3127  0.3166   0.3509  0.1038    1.2470   3.3813
multistart-64 30         0.0     0.0    0.1703  0.1727   5.7732  0.2591    1.4249  22.2857
              50         0.0     0.0    0.1306  0.1339  11.6219  0.5959    2.5310  19.5030
              100        0.0     0.0    0.2903  0.2929   6.7142  1.2870    0.9011   5.2169

CD and annealed Gibbs sampling: median objective change with the step -1.0% to 5.4%; time without / with the step 3.1 to 14.4

paired objective ratio on/off: median 1.0000, min 0.8500, max 1.3165, share lower with the step 0.57

CD sweep trace:
band  n  joint_scales  max_sweeps  sweeps  objective  feasible
none 30          True           1       1     0.2034      True
none 30          True           2       2     0.1554      True
none 30          True           3       3     0.1546      True
none 30          True           5       4     0.1546      True
none 30          True          10       4     0.1546      True
none 30          True          20       4     0.1546      True
none 30          True          50       4     0.1546      True
none 30          True         100       4     0.1546      True
none 30          True         200       4     0.1546      True
none 30         False           1       1     0.2777      True
none 30         False           2       2     0.1892      True
none 30         False           3       3     0.1811      True
none 30         False           5       5     0.1734      True
none 30         False          10      10     0.1667      True
none 30         False          20      20     0.1622      True
none 30         False          50      50     0.1549      True
none 30         False         100     100     0.1503      True
none 30         False         200     200     0.1489      True
 1.9 30          True           1       1     0.2956      True
 1.9 30          True           2       2     0.2868      True
 1.9 30          True           3       3     0.2669      True
 1.9 30          True           5       4     0.2669      True
 1.9 30          True          10       4     0.2669      True
 1.9 30          True          20       4     0.2669      True
 1.9 30          True          50       4     0.2669      True
 1.9 30          True         100       4     0.2669      True
 1.9 30          True         200       4     0.2669      True
 1.9 30         False           1       1     0.3376      True
 1.9 30         False           2       2     0.3224      True
 1.9 30         False           3       3     0.3179      True
 1.9 30         False           5       5     0.3124      True
 1.9 30         False          10      10     0.3001      True
 1.9 30         False          20      20     0.2861      True
 1.9 30         False          50      50     0.2651      True
 1.9 30         False         100     100     0.2354      True
 1.9 30         False         200     149     0.2027      True

## Correlation term: annealed Gibbs sampling (default settings) with weight w_rho, paired with the original codes


### cs: original code: median correlation error 0.197, relative to random samples 1.13; pairs 120
  w  pairs  f_red_median  f_red_q25  f_red_q75  f_red_min  f_lower  corr_median  corr_rel_median  corr_lower  both_lower  below_random  seconds_median  time_vs_w0_median  feasible
0.0    120        54.662     49.442     61.594     34.744      120        0.202            1.098          59          59            38           0.071              1.000       1.0
0.1    120        53.827     47.841     59.543     31.498      120        0.166            0.994          88          88            64           0.094              1.272       1.0
0.3    120        52.435     45.120     59.992     27.496      120        0.147            0.889         104         104            95           0.094              1.265       1.0
1.0    120        47.894     39.469     54.784     14.267      120        0.132            0.790         117         117           119           0.094              1.267       1.0
3.0    120        32.624     21.359     42.118    -20.189      115        0.119            0.711         119         114           120           0.093              1.268       1.0

Median f reduction (%) and correlation error by (T*, n)
            correlation_rmse                                 red                                
weight_corr              0.0    0.1    0.3    1.0    3.0     0.0     0.1     0.3     1.0     3.0
t_star n                                                                                        
0.2    10              0.247  0.238  0.224  0.205  0.173  59.791  61.885  57.669  54.811  46.138
       20              0.161  0.154  0.142  0.134  0.118  48.653  43.305  47.194  47.281  31.754
       30              0.141  0.122  0.113  0.104  0.089  49.905  51.719  52.647  45.928  31.461
       40              0.124  0.120  0.102  0.094  0.084  48.376  49.367  46.755  39.141  29.760
1.0    10              0.310  0.263  0.226  0.203  0.189  57.073  53.503  55.175  43.458  35.967
       20              0.291  0.196  0.179  0.148  0.133  55.823  50.391  44.288  47.727  30.432
       30              0.266  0.173  0.148  0.124  0.106  56.145  56.992  51.783  50.213  29.208
       40              0.220  0.146  0.132  0.109  0.092  48.297  48.409  46.433  37.227  21.256
3.0    10              0.256  0.250  0.224  0.206  0.188  65.612  67.166  62.725  61.060  51.072
       20              0.199  0.186  0.169  0.157  0.141  61.898  58.656  57.868  56.790  38.121
       30              0.175  0.166  0.143  0.131  0.117  56.857  60.485  55.096  48.192  25.290
       40              0.159  0.141  0.132  0.116  0.111  54.882  53.615  52.976  42.199  15.359

Median seconds by ['t_star', 'n'] and weight:
weight_corr    0.0    0.1    0.3    1.0    3.0
t_star n                                      
0.2    10    0.034  0.042  0.042  0.042  0.042
       20    0.061  0.078  0.078  0.078  0.078
       30    0.089  0.112  0.112  0.113  0.112
       40    0.117  0.149  0.148  0.149  0.151
1.0    10    0.031  0.042  0.041  0.040  0.040
       20    0.056  0.075  0.074  0.075  0.075
       30    0.080  0.108  0.108  0.109  0.108
       40    0.105  0.143  0.143  0.144  0.142
3.0    10    0.034  0.040  0.040  0.040  0.040
       20    0.061  0.074  0.074  0.074  0.074
       30    0.087  0.109  0.108  0.108  0.109
       40    0.117  0.143  0.143  0.145  0.143

Time / CS_Selection without its progress bar, range over (T*, n):
  w = 0: 0.62 to 0.87 (median seconds 0.031 to 0.117)
  w = 0.1: 0.84 to 1.19 (median seconds 0.040 to 0.149)
  w = 0.3: 0.84 to 1.19 (median seconds 0.040 to 0.148)
  w = 1: 0.85 to 1.20 (median seconds 0.040 to 0.149)
  w = 3: 0.84 to 1.19 (median seconds 0.040 to 0.151)

### hv: original code: median correlation error 0.259, relative to random samples 1.22; pairs 45
   w  pairs  f_red_median  f_red_q25  f_red_q75  f_red_min  f_lower  corr_median  corr_rel_median  corr_lower  both_lower  below_random  seconds_median  time_vs_w0_median  feasible
 0.0     45        63.351     57.552     71.068     32.398       45        0.249            1.353          20          20            12           0.276              1.000       1.0
 0.3     45        63.163     55.567     70.657     29.121       45        0.252            1.306          23          23            12           1.458              5.172       1.0
 1.0     45        63.098     52.519     69.379     32.101       45        0.241            1.249          28          28            12           1.531              5.094       1.0
 3.0     45        61.285     53.416     68.584     35.463       45        0.234            1.223          32          32            15           1.510              5.228       1.0
10.0     45        55.223     42.482     62.440     22.133       45        0.180            0.934          42          42            25           1.480              5.259       1.0

Median f reduction (%) and correlation error by n
            correlation_rmse                                 red                                
weight_corr             0.0    0.3    1.0    3.0    10.0    0.0     0.3     1.0     3.0     10.0
n                                                                                               
5                      0.373  0.371  0.383  0.328  0.341  45.218  45.204  44.375  40.604  38.967
10                     0.277  0.272  0.269  0.272  0.227  58.568  59.018  58.597  57.119  53.119
20                     0.247  0.242  0.236  0.229  0.176  66.634  64.837  63.874  64.832  55.522
30                     0.231  0.235  0.215  0.197  0.157  74.575  73.161  72.927  73.035  64.527
50                     0.219  0.225  0.194  0.165  0.144  73.402  75.753  72.677  69.141  62.440

Median seconds by ['n'] and weight:
weight_corr   0.0    0.3    1.0    3.0    10.0
n                                             
5            0.077  0.340  0.332  0.342  0.342
10           0.137  0.687  0.676  0.689  0.701
20           0.279  1.493  1.546  1.531  1.511
30           0.461  2.579  2.463  2.567  2.561
50           0.884  4.942  4.936  5.387  5.444

### hv: the cases at n <= 50 again, read directly from hv_opencl.csv (cross-check of the pairing above)
w = 0: cases 45, f lower 45, correlation lower 20, both 20, median f reduction 63.4%, median correlation 0.249 (OpenCL 0.259)
w = 0.3: cases 45, f lower 45, correlation lower 23, both 23, median f reduction 63.2%, median correlation 0.252 (OpenCL 0.259)
w = 1: cases 45, f lower 45, correlation lower 28, both 28, median f reduction 63.1%, median correlation 0.241 (OpenCL 0.259)
w = 3: cases 45, f lower 45, correlation lower 32, both 32, median f reduction 61.3%, median correlation 0.234 (OpenCL 0.259)
w = 10: cases 45, f lower 45, correlation lower 42, both 42, median f reduction 55.2%, median correlation 0.180 (OpenCL 0.259)

H+V median correlation error by n: suites of Shokrabadi et al., and by weight
    Shokrabadi et al.    0.0    0.3    1.0    3.0   10.0
n                                                       
5               0.377  0.373  0.371  0.383  0.328  0.341
10              0.274  0.277  0.272  0.269  0.272  0.227
20              0.230  0.247  0.242  0.236  0.229  0.176
30              0.243  0.231  0.235  0.215  0.197  0.157
50              0.201  0.219  0.225  0.194  0.165  0.144

## CS problems: size (from the files of CS_Selection)

 t_star  screened  coordinates  candidates_scale_le_5  coordinates_with_spread  pairs
    0.2      1225           31                    398                       30    435
    1.0      1225           31                    368                       30    435
    3.0      1225           31                    365                       30    435

## CS on the objective of CS_Selection (standard deviation with divisor n; SuiteSpot minimizes that objective)

        method  median_red     q25    q75  min_red  max_red  lower  pairs  median_seconds  median_red_eq1
greedy-default       1.844 -14.955 16.601  -64.480   44.727     64    120           0.004           1.448
    coordinate      13.195  -5.445 23.779  -62.514   45.258     80    120           0.006          13.758
     anneal-64      44.967  38.719 51.017    5.546   66.682    120    120           0.069          37.557

anneal-64, median reduction (%) by (T*, n):
t_star  n 
0.2     10    44.9
        20    38.5
        30    41.9
        40    43.9
1.0     10    42.4
        20    47.3
        30    51.5
        40    42.7
3.0     10    45.0
        20    46.7
        30    45.9
        40    46.3

CS_Selection: own objective (divisor n) and Eq. (1): medians 0.0406, 0.0480
anneal-64-corr0 suites of the Eq. (1) runs, scored on the objective of CS_Selection: median reduction 26.4%, range -53.5 to 56.0, lower in 106 of 120
anneal-64-corr1 suites of the Eq. (1) runs, scored on the objective of CS_Selection: median reduction 8.3%, range -102.6 to 46.0, lower in 76 of 120

## Like-for-like time: greedy with the settings of Shokrabadi et al. over every valid record (band off), against their notebook

n = 10: SuiteSpot greedy 0.0356 s (every valid record a candidate), notebook 257.6 s, ratio 7236
n = 30: SuiteSpot greedy 0.0685 s (every valid record a candidate), notebook 768.8 s, ratio 11224

## H+V and CS without pairing: every run of SuiteSpot against every run of the original code

H+V anneal-64: lower in 450 of 450 combinations
CS (Eq. (1)) anneal-64: lower in 1200 of 1200 combinations
H+V coordinate: lower in 436 of 450 combinations
CS (Eq. (1)) coordinate: lower in 1095 of 1200 combinations

## Same seed on the CPU and on the GPU (repeat runs, H+V, 10 seeds)

                max_rel_diff  median_rel_diff  other_suite
n   method                                                
30  anneal            0.0000           0.0000            1
    coordinate        0.2726           0.0000            3
    greedy            0.0459           0.0001            1
100 anneal            0.0410           0.0095            9
    coordinate        0.1478           0.0307           10
    greedy            0.0248           0.0001            1
median objective by device:
backend            cpu     gpu
n   method                    
30  anneal      0.1634  0.1634
    coordinate  0.2318  0.2318
    greedy      0.3217  0.3197
100 anneal      0.2805  0.2836
    coordinate  0.3122  0.3166
    greedy      0.3722  0.3705

## Joint scale step: runs that stopped at the sweep limit

coordinate: sweep limit 1000 ; runs at the limit: {(30, False): 0, (30, True): 0, (50, False): 0, (50, True): 0, (100, False): 0, (100, True): 0}

## SDOF ductility by lookup (NGA-West2 inelastic-response database), against the distribution the target implies


### cs: median over cases and seeds; err_median = |ln(median / target median)| x 100, err_beta = |beta - target beta|
                                        err_median  err_beta   beta  target_beta  coverage  clipped
model          R   method                                                                          
Bilinear       2.0 anneal-64-corr0           3.211     0.182  0.134        0.357     0.867      0.0
                   anneal-64-corr1           3.429     0.189  0.142        0.357     0.850      0.0
                   anneal-64-divn            3.670     0.188  0.140        0.357     0.867      0.0
                   coordinate-divn           3.774     0.173  0.145        0.357     0.850      0.0
                   cs-selection-matlab       3.968     0.164  0.147        0.357     0.875      0.0
               4.0 anneal-64-corr0          13.960     0.289  0.260        0.634     0.867      0.0
                   anneal-64-corr1          13.405     0.293  0.272        0.634     0.850      0.0
                   anneal-64-divn           12.360     0.272  0.259        0.634     0.867      0.0
                   coordinate-divn          14.613     0.266  0.274        0.634     0.850      0.0
                   cs-selection-matlab      14.422     0.261  0.283        0.634     0.875      0.0
               8.0 anneal-64-corr0          16.266     0.286  0.327        0.763     0.867      0.0
                   anneal-64-corr1          16.412     0.305  0.330        0.763     0.850      0.0
                   anneal-64-divn           15.511     0.281  0.336        0.763     0.867      0.0
                   coordinate-divn          18.505     0.278  0.336        0.763     0.850      0.0
                   cs-selection-matlab      18.367     0.283  0.335        0.763     0.875      0.0
BilinearTakeda 2.0 anneal-64-corr0           3.336     0.241  0.136        0.405     0.867      0.0
                   anneal-64-corr1           3.484     0.255  0.146        0.405     0.850      0.0
                   anneal-64-divn            3.758     0.246  0.148        0.405     0.867      0.0
                   coordinate-divn           4.216     0.238  0.150        0.405     0.850      0.0
                   cs-selection-matlab       4.103     0.241  0.156        0.405     0.875      0.0
               4.0 anneal-64-corr0          14.916     0.278  0.274        0.638     0.867      0.0
                   anneal-64-corr1          14.755     0.282  0.290        0.638     0.850      0.0
                   anneal-64-divn           14.407     0.287  0.292        0.638     0.867      0.0
                   coordinate-divn          15.525     0.251  0.299        0.638     0.850      0.0
                   cs-selection-matlab      14.254     0.262  0.301        0.638     0.875      0.0
               8.0 anneal-64-corr0          15.820     0.295  0.362        0.750     0.867      0.0
                   anneal-64-corr1          15.795     0.289  0.376        0.750     0.850      0.0
                   anneal-64-divn           15.357     0.278  0.375        0.750     0.867      0.0
                   coordinate-divn          18.304     0.287  0.374        0.750     0.850      0.0
                   cs-selection-matlab      17.776     0.269  0.388        0.750     0.875      0.0

cs: seed-to-seed standard deviation of ln(median mu), median beta and median of median mu; median over cases
                                        sd_ln_median   beta  median_mu
model          R   method                                             
Bilinear       2.0 anneal-64-corr0             0.015  0.128      1.700
                   anneal-64-corr1             0.018  0.137      1.713
                   anneal-64-divn              0.018  0.129      1.716
                   coordinate-divn             0.020  0.144      1.714
                   cs-selection-matlab         0.018  0.134      1.724
               4.0 anneal-64-corr0             0.024  0.260      3.225
                   anneal-64-corr1             0.029  0.256      3.259
                   anneal-64-divn              0.026  0.265      3.235
                   coordinate-divn             0.030  0.269      3.231
                   cs-selection-matlab         0.031  0.259      3.257
               8.0 anneal-64-corr0             0.035  0.324      6.687
                   anneal-64-corr1             0.038  0.310      6.764
                   anneal-64-divn              0.030  0.334      6.715
                   coordinate-divn             0.035  0.337      6.516
                   cs-selection-matlab         0.039  0.324      6.656
BilinearTakeda 2.0 anneal-64-corr0             0.016  0.134      1.703
                   anneal-64-corr1             0.017  0.140      1.700
                   anneal-64-divn              0.019  0.142      1.714
                   coordinate-divn             0.020  0.149      1.717
                   cs-selection-matlab         0.020  0.151      1.728
               4.0 anneal-64-corr0             0.027  0.273      3.171
                   anneal-64-corr1             0.028  0.273      3.193
                   anneal-64-divn              0.031  0.279      3.202
                   coordinate-divn             0.026  0.299      3.205
                   cs-selection-matlab         0.032  0.287      3.251
               8.0 anneal-64-corr0             0.037  0.354      6.601
                   anneal-64-corr1             0.040  0.358      6.609
                   anneal-64-divn              0.039  0.375      6.668
                   coordinate-divn             0.037  0.375      6.453
                   cs-selection-matlab         0.036  0.376      6.587
cs: median mu of each method / that of cs-selection-matlab, per case: median and range
method  anneal-64-corr0  anneal-64-corr1  anneal-64-divn  coordinate-divn  cs-selection-matlab
50%               0.997            1.002           1.003            0.997                  1.0
min               0.956            0.919           0.961            0.957                  1.0
max               1.034            1.042           1.078            1.045                  1.0

### hv: median over cases and seeds; err_median = |ln(median / target median)| x 100, err_beta = |beta - target beta|
                                     err_median  err_beta   beta  target_beta  coverage  clipped
model          R   method                                                                       
Bilinear       2.0 anneal-64-corr0       11.495     0.030  0.704        0.702     0.845      0.0
                   anneal-64-corr10      11.862     0.040  0.680        0.702     0.820      0.0
                   opencl                11.833     0.033  0.683        0.702     0.867      0.0
               4.0 anneal-64-corr0        9.542     0.068  0.844        0.779     0.845      0.0
                   anneal-64-corr10       8.865     0.054  0.809        0.779     0.820      0.0
                   opencl                10.872     0.043  0.798        0.779     0.867      0.0
               8.0 anneal-64-corr0        6.238     0.100  0.897        0.814     0.845      0.0
                   anneal-64-corr10       6.846     0.085  0.886        0.814     0.820      0.0
                   opencl                 8.782     0.049  0.855        0.814     0.867      0.0
BilinearTakeda 2.0 anneal-64-corr0       11.796     0.039  0.747        0.743     0.845      0.0
                   anneal-64-corr10      13.305     0.041  0.717        0.743     0.820      0.0
                   opencl                13.942     0.037  0.724        0.743     0.867      0.0
               4.0 anneal-64-corr0       10.057     0.088  0.908        0.829     0.845      0.0
                   anneal-64-corr10      10.182     0.068  0.881        0.829     0.820      0.0
                   opencl                12.937     0.050  0.849        0.829     0.867      0.0
               8.0 anneal-64-corr0        5.735     0.084  0.914        0.832     0.845      0.0
                   anneal-64-corr10       7.099     0.078  0.893        0.832     0.820      0.0
                   opencl                 8.910     0.054  0.852        0.832     0.867      0.0

hv: seed-to-seed standard deviation of ln(median mu), median beta and median of median mu; median over cases
                                     sd_ln_median   beta  median_mu
model          R   method                                          
Bilinear       2.0 anneal-64-corr0          0.077  0.701      1.998
                   anneal-64-corr10         0.074  0.684      1.947
                   opencl                   0.088  0.688      2.007
               4.0 anneal-64-corr0          0.080  0.837      4.789
                   anneal-64-corr10         0.082  0.811      4.526
                   opencl                   0.100  0.791      4.770
               8.0 anneal-64-corr0          0.085  0.902     12.374
                   anneal-64-corr10         0.077  0.868     11.840
                   opencl                   0.096  0.849     12.342
BilinearTakeda 2.0 anneal-64-corr0          0.087  0.733      2.088
                   anneal-64-corr10         0.078  0.711      1.977
                   opencl                   0.096  0.722      2.068
               4.0 anneal-64-corr0          0.080  0.915      5.151
                   anneal-64-corr10         0.096  0.875      4.720
                   opencl                   0.103  0.869      5.130
               8.0 anneal-64-corr0          0.072  0.913     13.517
                   anneal-64-corr10         0.087  0.884     13.377
                   opencl                   0.101  0.852     13.708
hv: median mu of each method / that of opencl, per case: median and range
method  anneal-64-corr0  anneal-64-corr10  opencl
50%               1.012             0.981     1.0
min               0.887             0.760     1.0
max               1.150             1.144     1.0

hv, signed: median log bias of the suite median against the target median, its standard deviation over sizes and seeds, and median of (dispersion - target dispersion)
                                     bias_median  bias_sd  dbeta_median
model          R   method                                              
Bilinear       2.0 anneal-64-corr0        -0.113    0.088         0.002
                   anneal-64-corr10       -0.117    0.100        -0.020
                   opencl                 -0.102    0.130        -0.020
               4.0 anneal-64-corr0        -0.082    0.115         0.062
                   anneal-64-corr10       -0.076    0.123         0.036
                   opencl                 -0.095    0.159         0.026
               8.0 anneal-64-corr0         0.007    0.130         0.092
                   anneal-64-corr10        0.030    0.127         0.067
                   opencl                 -0.028    0.174         0.030
BilinearTakeda 2.0 anneal-64-corr0        -0.118    0.093        -0.001
                   anneal-64-corr10       -0.132    0.101        -0.023
                   opencl                 -0.121    0.145        -0.025
               4.0 anneal-64-corr0        -0.088    0.119         0.083
                   anneal-64-corr10       -0.087    0.125         0.058
                   opencl                 -0.104    0.178         0.037
               8.0 anneal-64-corr0         0.004    0.118         0.080
                   anneal-64-corr10        0.007    0.121         0.064
                   opencl                 -0.042    0.172         0.038
cs: records outside the Cy grid (clipped), largest per suite: 6; suites with any: 308 of 3600; coverage 0.400 to 1.000
hv: records outside the Cy grid (clipped), largest per suite: 0; suites with any: 0 of 1740; coverage 0.650 to 1.000
residual standard deviation of the fit, range by case: {'cs': {'min': 0.135, 'max': 0.818}, 'hv': {'min': 0.182, 'max': 0.335}}
training rows by case: {'cs': {'min': 919, 'max': 919}, 'hv': {'min': 2155, 'max': 2155}}

regression behind the target distribution: R^2 and residual standard deviation, by case and model
                            r2  s_res  n_train
case model          R                         
cs   Bilinear       2.0  0.413  0.262    919.0
                    4.0  0.471  0.408    919.0
                    8.0  0.399  0.475    919.0
     BilinearTakeda 2.0  0.465  0.336    919.0
                    4.0  0.586  0.403    919.0
                    8.0  0.481  0.485    919.0
hv   Bilinear       2.0  0.942  0.192   2155.0
                    4.0  0.927  0.246   2155.0
                    8.0  0.887  0.318   2155.0
     BilinearTakeda 2.0  0.928  0.225   2155.0
                    4.0  0.928  0.258   2155.0
                    8.0  0.900  0.306   2155.0

## Reference suite (512 chains, 60 sweeps, seed 0) against every other run of the same case

case  t_star   n  reference  best_other  beaten  best_other_rel
  hv     NaN   5     2.1999      2.1943    True          0.9974
  hv     NaN  10     0.5599      0.5562    True          0.9934
  hv     NaN  20     0.1994      0.2052   False          1.0289
  hv     NaN  30     0.1335      0.1459   False          1.0925
  hv     NaN  50     0.1090      0.1226   False          1.1253
  hv     NaN  75     0.1485      0.1518   False          1.0225
  hv     NaN 100     0.2728      0.2792   False          1.0233
  hv     NaN 150     1.3121      1.3129   False          1.0006
  cs     0.2  10     0.0672      0.0710   False          1.0570
  cs     0.2  20     0.0282      0.0283   False          1.0047
  cs     0.2  30     0.0174      0.0189   False          1.0878
  cs     0.2  40     0.0118      0.0148   False          1.2554
  cs     1.0  10     0.0616      0.0602    True          0.9767
  cs     1.0  20     0.0222      0.0217    True          0.9788
  cs     1.0  30     0.0146      0.0164   False          1.1229
  cs     1.0  40     0.0138      0.0160   False          1.1588
  cs     3.0  10     0.0470      0.0434    True          0.9221
  cs     3.0  20     0.0136      0.0157   False          1.1531
  cs     3.0  30     0.0092      0.0097   False          1.0647
  cs     3.0  40     0.0071      0.0074   False          1.0551
cases where another run is lower: 5 of 20

## Grid of conditional spectra: does the pool size separate the poor target sets (objective above 0.2)?

smallest pool of a target set at or below 0.2: 202
pools below 202: 9 target sets, 9 above 0.2
pools 202 to 343: 27 target sets, 5 above 0.2, 22 at or below

## Building example (Section 5.6): records

candidates 368, with time series 361; in a stored suite 251, of them with time series 250
files: {'NGA-West2': 197, '2005 database': 164} | missing RSN: [4744, 4781, 4787, 4798, 4800, 4816, 4820] | of them in a stored suite: [4781]
largest spectral difference from the selection database at T*/3, T* and 2T*, by source, % (median, largest): {'2005 database': {'median': 1.5, 'max': 4.9}, 'NGA-West2': {'median': 0.1, 'max': 1.6}}
analyses: 2166 | status: {'completed': 2166}

## Building example (Section 5.6): Table 3 and the text, peak story drift ratio and peak roof acceleration

                median_dispersion             median_pct            
R                             2.0   4.0   8.0        2.0   4.0   8.0
method                                                              
cs_selection                 0.23  0.36  0.37       2.18  2.46  2.88
anneal                       0.22  0.35  0.35       2.17  2.43  2.86
anneal_corr1                 0.22  0.34  0.34       2.17  2.45  2.87
anneal_divn                  0.22  0.35  0.36       2.18  2.45  2.84
coordinate_divn              0.21  0.32  0.35       2.16  2.42  2.85
suites: 200 | not analyzed in full: [{'n': 40, 'method': 'anneal_divn', 'seed': 2, 'used': 39}]

### drift: suite of SuiteSpot against the paired suite of CS_Selection
ratio of the medians: 0.851 to 1.172
median ratio by search and strength: 0.982 to 1.000
by suite size, share within 10% and range: {10: '84.2%, 0.861 to 1.172', 20: '95.0%, 0.851 to 1.093', 30: '100.0%, 0.907 to 1.073', 40: '100.0%, 0.930 to 1.053'}
dispersion lower than CS_Selection's by a median of 0.001 to 0.038, in 21 to 30 of 40 pairs, by search and strength
seed-to-seed standard deviation of the log median, by size and strength:
                   min    max
method                       
cs_selection     0.011  0.057
anneal           0.013  0.054
anneal_corr1     0.016  0.058
anneal_divn      0.011  0.069
coordinate_divn  0.008  0.036
dispersion, median by selection and strength: 0.208 to 0.371
median response by strength, median over selections: {2.0: 0.0217, 4.0: 0.0245, 8.0: 0.0286}
residual of the fitted reference, by strength: {2.0: 0.193, 4.0: 0.228, 8.0: 0.216}

### roof_acc: suite of SuiteSpot against the paired suite of CS_Selection
ratio of the medians: 0.946 to 1.034
median ratio by search and strength: 0.997 to 1.001
by suite size, share within 10% and range: {10: '100.0%, 0.946 to 1.029', 20: '100.0%, 0.972 to 1.034', 30: '100.0%, 0.984 to 1.013', 40: '100.0%, 0.989 to 1.018'}
dispersion lower than CS_Selection's by a median of -0.003 to 0.008, in 17 to 32 of 40 pairs, by search and strength
seed-to-seed standard deviation of the log median, by size and strength:
                   min    max
method                       
cs_selection     0.002  0.013
anneal           0.002  0.012
anneal_corr1     0.001  0.014
anneal_divn      0.002  0.009
coordinate_divn  0.002  0.011
dispersion, median by selection and strength: 0.034 to 0.054
median response by strength, median over selections: {2.0: 1.2102, 4.0: 0.6644, 8.0: 0.3656}
residual of the fitted reference, by strength: {2.0: 0.036, 4.0: 0.023, 8.0: 0.029}
