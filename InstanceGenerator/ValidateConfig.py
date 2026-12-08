from AMMMGlobals import AMMMException


class ValidateConfig(object):
    @staticmethod
    def validate(data):
        requiredParameters = [
            'instancesDirectory', 'fileNamePrefix', 'fileNameExtension',
            'numInstances', 'minN', 'maxN', 'minL', 'maxL', 'minU', 'maxU',
            'minProfit', 'maxProfit', 'minEnergy', 'maxEnergy',
            'feasibleProfitPercent',
        ]
        for parameter in requiredParameters:
            if not hasattr(data, parameter):
                raise AMMMException(
                    'Parameter(%s) has not been specified in Configuration'
                    % parameter
                )

        for parameter in (
            'instancesDirectory', 'fileNamePrefix', 'fileNameExtension'
        ):
            value = getattr(data, parameter)
            if not isinstance(value, str) or not value:
                raise AMMMException(
                    '%s has to be a non-empty string.' % parameter
                )

        if not isinstance(data.numInstances, int) or data.numInstances <= 0:
            raise AMMMException('numInstances has to be a positive integer.')

        integerParameters = [
            'minN', 'maxN', 'minL', 'maxL', 'minU', 'maxU',
            'minProfit', 'maxProfit', 'minEnergy', 'maxEnergy',
            'feasibleProfitPercent',
        ]
        for parameter in integerParameters:
            if not isinstance(getattr(data, parameter), int):
                raise AMMMException('%s has to be an integer.' % parameter)

        if data.minN < 1 or data.maxN < data.minN:
            raise AMMMException('N range must satisfy 1 <= minN <= maxN.')
        if data.minL < 1 or data.maxL < data.minL:
            raise AMMMException('L range must satisfy 1 <= minL <= maxL.')
        if data.minU < 1 or data.maxU < data.minU:
            raise AMMMException('U range must satisfy 1 <= minU <= maxU.')
        if data.minN < max(data.minL, data.minU) or data.maxU < data.minL:
            raise AMMMException('Ranges must allow 1 <= L <= U <= N.')
        if data.minProfit < 0 or data.maxProfit < data.minProfit:
            raise AMMMException(
                'Profit range must satisfy 0 <= minProfit <= maxProfit.'
            )
        if data.minEnergy < 0 or data.maxEnergy < data.minEnergy:
            raise AMMMException(
                'Energy range must satisfy 0 <= minEnergy <= maxEnergy.'
            )
        if not 1 <= data.feasibleProfitPercent <= 100:
            raise AMMMException(
                'feasibleProfitPercent has to be between 1 and 100.'
            )

        if hasattr(data, 'seed') and not isinstance(data.seed, int):
            raise AMMMException('seed has to be an integer.')

        hasPeriods = hasattr(data, 'periods')
        hasTargets = hasattr(data, 'targetMinutes')
        if hasPeriods != hasTargets:
            raise AMMMException(
                'periods and targetMinutes must both be specified.'
            )
        if hasPeriods:
            data.periods = list(data.periods)
            data.targetMinutes = list(data.targetMinutes)
            if (
                len(data.periods) != data.numInstances
                or len(data.targetMinutes) != data.numInstances
            ):
                raise AMMMException(
                    'periods and targetMinutes must each contain '
                    'numInstances values.'
                )
            for N in data.periods:
                if (
                    not isinstance(N, int)
                    or N < data.minN
                    or N > data.maxN
                    or N < max(data.minL, data.minU)
                ):
                    raise AMMMException(
                        'Each period count must be an integer in the '
                        'configured N range and allow 1 <= L <= U <= N.'
                    )
            for minutes in data.targetMinutes:
                if not isinstance(minutes, int) or minutes <= 0:
                    raise AMMMException(
                        'Each targetMinutes value must be a positive integer.'
                    )
