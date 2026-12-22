"""Native tool formats advertised by model families."""
PROTOCOLS = {'qwen':'native', 'gpt-oss':'harmony', 'deepseek':'dsml',
             'deepseek41':'dsml41', 'minimax':'minimax', 'mimo':'mimo', 'glm':'glm'}

def native_protocol(family):
    return PROTOCOLS.get(family,'json')
