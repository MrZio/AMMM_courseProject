import os
import re

from AMMMGlobals import AMMMException


class DATAttributes(object):
    pass


class DATParser(object):
    @staticmethod
    def _tryParse(value):
        try:
            return int(value)
        except ValueError:
            return value

    @staticmethod
    def parse(filePath):
        if not os.path.exists(filePath):
            raise AMMMException('The file (%s) does not exist' % filePath)

        with open(filePath, 'r', encoding='utf-8') as fileHandler:
            fileContent = fileHandler.read()

        fileContent = re.sub(r'#.*$', '', fileContent, flags=re.MULTILINE)
        datAttr = DATAttributes()
        pattern = re.compile(
            r'^\s*([a-zA-Z]\w*)\s*=\s*(.*?)\s*;',
            re.MULTILINE | re.DOTALL,
        )
        entries = pattern.findall(fileContent)
        for name, value in entries:
            value = value.strip()
            if value.startswith('[') and value.endswith(']'):
                contents = value[1:-1].strip()
                parsedValue = [
                    DATParser._tryParse(item)
                    for item in contents.split()
                ]
            else:
                parsedValue = DATParser._tryParse(value.strip('"\''))
            if hasattr(datAttr, name):
                raise AMMMException('Duplicate parameter(%s) in DAT file.' % name)
            setattr(datAttr, name, parsedValue)

        if not entries:
            raise AMMMException('No parameters found in DAT file (%s).' % filePath)
        return datAttr
