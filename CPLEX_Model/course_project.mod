int N = ...; // Number of time periods
int L = ...; // Minimum run length (consecutive ON periods)
int U = ...; // Maximum run length (consecutive ON periods)
int T = ...; // Minimum profit threshold

int P[1..N] = ...; // Profit obtained if the machine is ON in period i
int E[1..N] = ...; // Energy consumed if the machine is ON in period i

//>>>>>>>>>>>>>>>>

// x[i] = 1 if the machine is ON in period i, 0 if it is OFF
dvar boolean x[0..N];

//<<<<<<<<<<<<<<<<

execute {
}

minimize

// Total energy consumed in the periods where the machine is ON
sum(i in 1..N) E[i] * x[i];

subject to {

    // INITIAL BOUNDARY
    // The machine is OFF before period 1
    x[0] <= 0;
	
	// MINIMUM RUN LENGTH
	// if the machine is switched ON at i
    // it must also be ON from i+1 to i+L-1
    forall(i in 1..N-L+1) {
	    forall(j in i+1..i+L-1) {
	        x[i] - x[i-1] <= x[j];
	    }
	}
    
    // FINAL BOUNDARY 
	// The machine must be OFF right after period N
    // A run starting at i > N-L+1 could not last L periods before N
    forall(i in N-L+2..N) {
        x[i] <= x[i-1];
    }        
    
    // MAXIMUM RUN LENGTH
    // Any window of U+1 consecutive periods must contain at least one OFF period.
    forall(i in 1..N-U) {
        sum(j in i..i+U) x[j] <= U;
    }
	
	// MINIMUM PROFIT TRESHOLD
    sum(i in 1..N) P[i] * x[i] >= T;

    //<<<<<<<<<<<<<<<<
}

// You can run an execute block if needed.

execute {
    var sizes = new Array(5000, 10000, 15000, 20000, 25000, 30000, 35000, 40000);
    var labels = new Array("1min", "1min", "3min", "6min", "10min", "14min", "19min", "26min");
    var solName = "solution_N" + N;
    for (var k = 0; k < 8; k++) {
        if (sizes[k] == N)
            solName = "CPLEX_" + labels[k] + "_N" + N;
    }
    var solFile = new IloOplOutputFile(solName + ".sol");
    var i = 1;
    var onPeriods = 0;
    var runs = 0;
    var totalProfit = 0;
    var totalEnergy = 0;

    while (i <= N) {
        if (x[i] > 0.5) {
            var start = i;
            runs++;

            while (i <= N && x[i] > 0.5) {
                onPeriods++;
                totalProfit += P[i];
                totalEnergy += E[i];
                i++;
            }

            solFile.writeln(start, " ", i - 1);
            if (N <= 1000)
                writeln(start, " ", i - 1);
        } else {
            i++;
        }
    }

    writeln("ON periods: ", onPeriods);
    writeln("ON runs: ", runs);
    writeln("Profit: ", totalProfit, " (minimum ", T, ")");
    writeln("Energy: ", totalEnergy);
    solFile.close();
    writeln("Solution written to ", solName, ".sol");
}
