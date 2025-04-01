# Occult-MoE

Source code for paper "Occult: Optimizing Collaborative Communication across Experts for Accelerated Parallel MoE Training and Inference"

## Overview

We present Occult, an algorithm-system co-design solution for communication-efficient expert parallelism. 
- We merge the token replicas transmitted to the same GPU into a single one to reduce all-to-all communication volume, together with a refactored matrix multiplication kernel tailored for this communication strategy to diminish unnecessary memory footprint.
- We reschedule the expert placement in expert parallelism using a profiling dataset, aiming at clustering the frequently co-activated experts to boost the efficient all-to-all communication.
- Occult can be integrated to both training and inference for MoE-based LLMs to achieve wall-clock speedup under heavy workloads.

## Experiments

We examine the expert-parallelized training with 8- and 16- way expert parallelism using Occult, along with the evaluations on downstream tasks to validate the effectiveness of collaboration pruning.

### 8-way expert parallelism (1 node)

Devices: 8 x NVIDIA A6000 Ada

#### Latency Analysis

<table border="0">
  <tr>
    <th colspan="8" style="text-align: center;">DeepSeek-MoE (Avg Latency Per Training Step, s)</th>
  </tr>
  <tr>
    <td>Batch Size</td>
    <td>16</td>
    <td>20</td>
    <td>24</td>
    <td>28</td>
    <td>32</td>
    <td>36</td>
    <td>40</td>
  </tr>
  <tr>
    <td>Occult (Prune, 1 GPU)</td>
    <td>3.93</td>
    <td>5.23</td>
    <td>6.25</td>
    <td>7.38</td>
    <td>8.50</td>
    <td>9.54</td>
    <td>10.88</td>
  </tr>
  </tr>
    <td>Occult (Prune, 2 GPUs)</td>
    <td>4.44</td>
    <td>5.96</td>
    <td>7.05</td>
    <td>8.10</td>
    <td>9.31</td>
    <td>10.43</td>
    <td>11.64</td>
  </tr>
  </tr>
    <td>Occult (Prune, 3 GPUs)</td>
    <td>5.54</td>
    <td>7.05</td>
    <td>8.44</td>
    <td>9.75</td>
    <td>10.95</td>
    <td>12.10</td>
    <td>13.40</td>
  </tr>
  </tr>
    <td>Occult (Prune, 4 GPUs)</td>
    <td>6.02</td>
    <td>7.66</td>
    <td>9.14</td>
    <td>10.70</td>
    <td>11.92</td>
    <td>13.16</td>
    <td>14.80</td>
  </tr>
  </tr>
    <td>Occult (Prune, 5 GPUs)</td>
    <td>6.39</td>
    <td>7.82</td>
    <td>9.30</td>
    <td>10.86</td>
    <td>12.04</td>
    <td>13.21</td>
    <td>14.91</td>
  </tr>
  </tr>
    <td>MegaBlocks (Sparse)</td>
    <td>8.36</td>
    <td>10.40</td>
    <td>12.41</td>
    <td>14.38</td>
    <td>16.56</td>
    <td></td>
    <td></td>
  </tr>
  </tr>
    <td>MegaBlocks (Grouped)</td>
    <td>8.09</td>
    <td>10.23</td>
    <td>12.09</td>
    <td>14.04</td>
    <td>16.33</td>
    <td></td>
    <td></td>
  </tr>
</table>

#### Performance Analysis

<table border="0">
  <tr>
    <th colspan="9" style="text-align: center;">DeepSeek-MoE Evaluation</th>
  </tr>
  </tr>
    <td>Task</td>
    <td>Strategy</td>
    <td>No Tuning</td>
    <td>Pruning within 1 GPU</td>
    <td>Pruning within 2 GPUs</td>
    <td>Pruning within 3 GPUs</td>
    <td>Pruning within 4 GPUs</td>
    <td>Pruning within 5 GPUs</td>
    <td>No Pruning</td>
  </tr>
  </tr>
    <td rowspan="2">MMLU</td>
    <td>Router-based</td>
    <td rowspan="2">37.95</td>
    <td>35.04</td>
    <td>40.41</td>
    <td>41.34</td>
    <td>41.43</td>
    <td>41.19</td>
    <td rowspan="2">38.66</td>
  </tr>
  </tr>
    <td>Similarity-based</td>
    <td>33.68</td>
    <td>39.80</td>
    <td><b>41.74</td>
    <td>41.40</td>
    <td>41.48</td>
  </tr>
  </tr>
    <td rowspan="2">OpenBookQA</td>
    <td>Router-based</td>
    <td rowspan="2">32.20</td>
    <td>33.8</td>
    <td>36.2</td>
    <td>37.2</td>
    <td><c>37.8</td>
    <td>37.2</td>
    <td rowspan="2">34.20</td>
  </tr>
  </tr>
    <td>Similarity-based</td>
    <td>33.4</td>
    <td>36.4</td>
    <td>36.8</td>
    <td><b>37.8</td>
    <td>37.2</td>
  </tr>
  </tr>
    <td rowspan="2">MathQA</td>
    <td>Router-based</td>
    <td rowspan="2">31.19</td>
    <td>32.93</td>
    <td>35.08</td>
    <td>34.97</td>
    <td>35.95</td>
    <td><b>36.08</td>
    <td rowspan="2">33.77</td>
  </tr>
  </tr>
    <td>Similarity-based</td>
    <td>33.17</td>
    <td>34.94</td>
    <td>35.51</td>
    <td>35.24</td>
    <td>35.61</td>
  </tr>
  </tr>
    <td rowspan="2">RACE</td>
    <td>Router-based</td>
    <td rowspan="2">38.85</td>
    <td>38.66</td>
    <td><b>40.38</td>
    <td>39.71</td>
    <td>39.71</td>
    <td>39.14</td>
    <td rowspan="2">40.10</td>
  </tr>
  </tr>
    <td>Similarity-based</td>
    <td>37.8</td>
    <td>38.85</td>
    <td>39.23</td>
    <td>39.71</td>
    <td>39.9</td>
  </tr>
  </tr>
    <td rowspan="2">SST-2</td>
    <td>Router-based</td>
    <td rowspan="2">64.68</td>
    <td>58.72</td>
    <td>64.22</td>
    <td>68.12</td>
    <td>72.36</td>
    <td>70.76</td>
    <td rowspan="2"><b>78.33</td>
  </tr>
  </tr>
    <td>Similarity-based</td>
    <td>61.7</td>
    <td>59.75</td>
    <td>70.64</td>
    <td>71.56</td>
    <td>70.53</td>
  </tr>
</table>

### 16-way expert parallelism (2 nodes)

Devices: 2 x 8 x NVIDIA A6000 Ada

#### Latency Analysis

<table border="0">
  <tr>
    <th colspan="8" style="text-align: center;">DeepSeek-MoE (Avg Latency Per Training Step, s)</th>
  </tr>
  <tr>
    <td>Batch Size</td>
    <td>16</td>
    <td>20</td>
    <td>24</td>
    <td>28</td>
    <td>32</td>
    <td>36</td>
    <td>40</td>
  </tr>
  </tr>
    <td>Occult (Prune, 2 GPUs)</td>
    <td>7.12</td>
    <td>8.36</td>
    <td>9.55</td>
    <td>10.36</td>
    <td>11.43</td>
    <td>12.56</td>
    <td>13.69</td>
  </tr>
  </tr>
    <td>Occult (Prune, 3 GPUs)</td>
    <td>7.84</td>
    <td>9.08</td>
    <td>10.25</td>
    <td>11.65</td>
    <td>12.78</td>
    <td>13.87</td>
    <td>14.99</td>
  </tr>
  </tr>
    <td>Occult (Prune, 4 GPUs)</td>
    <td>8.27</td>
    <td>9.73</td>
    <td>10.93</td>
    <td>12.24</td>
    <td>13.46</td>
    <td>14.59</td>
    <td>15.75</td>
  </tr>
  </tr>
    <td>Occult (Prune, 5 GPUs)</td>
    <td>8.79</td>
    <td>9.92</td>
    <td>11.10</td>
    <td>12.43</td>
    <td>13.76</td>
    <td>14.72</td>
    <td>15.82</td>
  </tr>
  </tr>
    <td>MegaBlocks (Sparse)</td>
    <td>10.68</td>
    <td>12.81</td>
    <td>14.97</td>
    <td>16.93</td>
    <td>19.12</td>
    <td></td>
    <td></td>
  </tr>
  </tr>
    <td>MegaBlocks (Grouped)</td>
    <td>10.54</td>
    <td>12.78</td>
    <td>14.90</td>
    <td>16.87</td>
    <td>19.97</td>
    <td></td>
    <td></td>
  </tr>
</table>

#### Performance Analysis

<table border="0">
  <tr>
    <th colspan="8" style="text-align: center;">DeepSeek-MoE Evaluation</th>
  </tr>
  </tr>
    <td>Task</td>
    <td>Strategy</td>
    <td>No Tuning</td>
    <td>Pruning within 2 GPUs</td>
    <td>Pruning within 3 GPUs</td>
    <td>Pruning within 4 GPUs</td>
    <td>Pruning within 5 GPUs</td>
    <td>No Pruning</td>
  </tr>
  </tr>
    <td rowspan="2">MMLU</td>
    <td>Router-based</td>
    <td rowspan="2">37.95</td>
    <td>39.69</td>
    <td>40.37</td>
    <td>41.23</td>
    <td><b><b>41.62</td>
    <td rowspan="2">38.66</td>
  </tr>
  </tr>
    <td>Similarity-based</td>
    <td>39.23</td>
    <td>40.25</td>
    <td>41.31</td>
    <td>41.61</td>
  </tr>
  </tr>
    <td rowspan="2">OpenBookQA</td>
    <td>Router-based</td>
    <td rowspan="2">32.20</td>
    <td>36.2</td>
    <td>36.8</td>
    <td>37.6</td>
    <td>37.2</td>
    <td rowspan="2">34.20</td>
  </tr>
  </tr>
    <td>Similarity-based</td>
    <td>36.2</td>
    <td>36.4</td>
    <td>37.8</td>
    <td><b>38.6</td>
  </tr>
  </tr>
    <td rowspan="2">MathQA</td>
    <td>Router-based</td>
    <td rowspan="2">31.19</td>
    <td>35.61</td>
    <td>35.14</td>
    <td>35.21</td>
    <td><b>35.78</td>
    <td rowspan="2">33.77</td>
  </tr>
  </tr>
    <td>Similarity-based</td>
    <td>34.84</td>
    <td>35.21</td>
    <td>35.68</td>
    <td>35.71</td>
  </tr>
  </tr>
    <td rowspan="2">RACE</td>
    <td>Router-based</td>
    <td rowspan="2">38.85</td>
    <td>38.66</td>
    <td>39.04</td>
    <td>39.9</td>
    <td>38.95</td>
    <td rowspan="2"><b>40.10</td>
  </tr>
  </tr>
    <td>Similarity-based</td>
    <td>38.85</td>
    <td>39.04</td>
    <td>39.43</td>
    <td>39.43</td>
  </tr>
  </tr>
    <td rowspan="2">SST-2</td>
    <td>Router-based</td>
    <td rowspan="2">64.68</td>
    <td>71.9</td>
    <td>66.74</td>
    <td>75</td>
    <td>70.64</td>
    <td rowspan="2"><b>78.33</td>
  </tr>
  </tr>
    <td>Similarity-based</td>
    <td>56.77</td>
    <td>75.23</td>
    <td>73.97</td>
    <td>70.64</td>
  </tr>
</table>
