import os
import sys

from AMMMGlobals import AMMMException
from DATParser import DATParser
from InstanceGenerator import InstanceGenerator
from ValidateConfig import ValidateConfig


def run(configFile=None):
    try:
        generatorDirectory = os.path.dirname(os.path.abspath(__file__))
        if configFile is None:
            configFile = os.path.join(
                generatorDirectory, 'config', 'config.dat'
            )
        elif not os.path.isabs(configFile):
            configFile = os.path.abspath(configFile)

        print('AMMM Instance Generator')
        print('-----------------------')
        print('Reading Config file %s...' % configFile)
        config = DATParser.parse(configFile)
        ValidateConfig.validate(config)
        if not os.path.isabs(config.instancesDirectory):
            config.instancesDirectory = os.path.join(
                generatorDirectory, config.instancesDirectory
            )
        print('Creating Instances...')
        generatedPaths = InstanceGenerator(config).generate()
        print('Done')
        for path in generatedPaths:
            print('Generated %s' % os.path.basename(path))
        return 0
    except (AMMMException, OSError) as error:
        print('Exception: %s' % error, file=sys.stderr)
        return 1


if __name__ == '__main__':
    sys.exit(run(sys.argv[1] if len(sys.argv) > 1 else None))
