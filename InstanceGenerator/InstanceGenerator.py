import os
import random

from AMMMGlobals import AMMMException


class InstanceGenerator(object):
    vectorChunkSize = 8192

    def __init__(self, config):
        self.config = config

    @staticmethod
    def _randomValues(size, minimum, maximum, seed):
        generator = random.Random(seed)
        for _ in range(size):
            yield generator.randint(minimum, maximum)

    def _writeVector(self, output, name, values):
        output.write('%s = [\n' % name)
        while True:
            chunk = []
            try:
                for _ in range(self.vectorChunkSize):
                    chunk.append(str(next(values)))
            except StopIteration:
                pass
            if not chunk:
                break
            output.write('  %s\n' % ' '.join(chunk))
        output.write('];\n')

    def generate(self):
        config = self.config
        instancesDirectory = config.instancesDirectory
        if not os.path.isabs(instancesDirectory):
            instancesDirectory = os.path.abspath(instancesDirectory)
        if not os.path.isdir(instancesDirectory):
            os.makedirs(instancesDirectory)

        # Optional seed: with the same configuration and seed, the generator
        # produces exactly the same instances (reproducibility).
        seed = getattr(config, 'seed', None)
        if seed is not None:
            random.seed(seed)

        generatedPaths = []
        periods = getattr(config, 'periods', None)
        targetMinutes = getattr(config, 'targetMinutes', None)
        for i in range(config.numInstances):
            if periods is not None:
                N = periods[i]
                fileName = '%s_%dmin_N%d.%s' % (
                    config.fileNamePrefix,
                    targetMinutes[i],
                    N,
                    config.fileNameExtension,
                )
            else:
                N = random.randint(config.minN, config.maxN)
                fileName = '%s_%d.%s' % (
                    config.fileNamePrefix,
                    i,
                    config.fileNameExtension,
                )

            L = random.randint(
                config.minL,
                min(config.maxL, N, config.maxU),
            )
            U = random.randint(max(L, config.minU), min(config.maxU, N))
            profitSeed = random.getrandbits(64)
            energySeed = random.getrandbits(64)

            cycleLength = U + 1
            finalRunLength = N % cycleLength
            keepFinalRun = finalRunLength == 0 or finalRunLength >= L
            feasibleProfit = sum(
                profit
                for period, profit in enumerate(self._randomValues(
                    N,
                    config.minProfit,
                    config.maxProfit,
                    profitSeed,
                ))
                if period % cycleLength < U
                and (
                    keepFinalRun
                    or period < N - finalRunLength
                )
            )
            threshold = (
                feasibleProfit * config.feasibleProfitPercent // 100
            )

            instancePath = os.path.join(instancesDirectory, fileName)
            with open(instancePath, 'w', encoding='utf-8', newline='\n') as fInstance:
                fInstance.write('N = %d;\n' % N)
                fInstance.write('L = %d;\n' % L)
                fInstance.write('U = %d;\n' % U)
                fInstance.write('T = %d;\n\n' % threshold)
                self._writeVector(
                    fInstance,
                    'P',
                    self._randomValues(
                        N,
                        config.minProfit,
                        config.maxProfit,
                        profitSeed,
                    ),
                )
                self._writeVector(
                    fInstance,
                    'E',
                    self._randomValues(
                        N,
                        config.minEnergy,
                        config.maxEnergy,
                        energySeed,
                    ),
                )
            generatedPaths.append(instancePath)
        return generatedPaths
