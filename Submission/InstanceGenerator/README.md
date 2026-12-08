# Machine Instance Generator

## Requirements

- Python 3.8 or later.

## Generating instances

Open PowerShell and navigate to the project directory:

```powershell
cd "C:\path\to\Python code\MachineInstanceGenerator"
python Main.py
```

By default, the program uses `config/config.dat` and generates the instance `output/small_0.dat`.

To use the benchmark configuration, run:

```powershell
python Main.py config\benchmark.dat
```

A different configuration file can also be specified using its absolute path:

```powershell
python Main.py "C:\path\to\my_config.dat"
```

The output directory is created automatically if it does not exist. Relative output paths specified in the configuration file are interpreted from the project directory.

## Configuration parameters

The sample configuration files share the following parameters:

| Parameter | Description |
|---|---|
| `instancesDirectory` | Directory where the generated instances are saved. |
| `fileNamePrefix` | Prefix used for the output filenames. |
| `fileNameExtension` | Extension of the generated files. |
| `numInstances` | Number of instances to generate. |
| `minN`, `maxN` | Minimum and maximum number of periods. Set both to the same value to use a fixed horizon length. |
| `minL`, `maxL` | Range of possible minimum ON-run lengths. |
| `minU`, `maxU` | Range of possible maximum ON-run lengths. |
| `minProfit`, `maxProfit` | Inclusive range of integer values assigned to each `P[i]`. |
| `minEnergy`, `maxEnergy` | Inclusive range of integer values assigned to each `E[i]`. |
| `feasibleProfitPercent` | Percentage of the profit of a known feasible schedule used to calculate the target profit `T` (from 1 to 100). |
| `seed` (optional) | Integer seed of the random generator. With the same configuration and seed, the same instances are generated. |

If both `periods` and `targetMinutes` are specified, the generator creates one instance for each combination of values. The `targetMinutes` value is used as a label in the filename. It does not set a CPLEX time limit or represent a guaranteed solution time.

In one test environment, instances with `L=2`, `U=5` and `feasibleProfitPercent=90` took approximately 59 seconds for `N=200000` and 115 seconds for `N=400000` to generate. These measurements are provided as a reference; generation times may vary depending on the machine. Execution times for larger instances have not yet been measured.

## Feasibility of generated instances

The generator constructs a feasible ON/OFF schedule before setting the minimum profit threshold. The schedule is built by repeating `U` consecutive ON periods followed by one OFF period. The final ON run is checked to ensure that it is either absent or has a length of at least `L`.

The profit obtained from this schedule is then used to calculate the target threshold:

```text
T = floor(schedule_profit * feasibleProfitPercent / 100)
```

This construction ensures that the generated instance has a known feasible schedule. When `feasibleProfitPercent` is set to 100, the target profit equals the profit of that schedule. This does not necessarily correspond to the maximum profit achievable for the instance.

## Memory usage

The profit (`P`) and energy (`E`) vectors are written to the output file in chunks rather than being stored entirely in memory. This limits memory consumption when generating instances with a large number of periods.

However, generation time and output file size still increase with the instance size.