"""'Mixed' (unknown-attacker) setting for the ACL 2027 resubmission.

Each example is attacked by ONE attacker from a fixed pool, chosen by a stable hash of
the example text. Every defence row (static, MACABEU-off, online) therefore faces the same
attacker on the same example, and the defender is never told which one it is.
TextFooler and PSO were not used to generate MACABEU's offline training data, so part of
the stream is unseen by the policy. Needs the bodega_atk env (TextFooler uses TF-Hub USE).
"""
import hashlib

import OpenAttack

from utils.data_mappings import SEPARATOR_CHAR
from utils.no_ssl_verify import no_ssl_verify
from victims.unk_fix_wrapper import UNK_TEXT

MIXED_POOL = ['DeepWordBug', 'BERTattack', 'PWWS', 'Genetic', 'TextFooler', 'PSO']


def pick(text, pool=MIXED_POOL):
    """Index of the attacker for this example (stable across runs, scripts and machines)."""
    return int(hashlib.md5(text.encode('utf-8')).hexdigest(), 16) % len(pool)


def bodega_attacker(name, device):
    """Same settings as BODEGA runs/attack.py and the MACABEU eval scripts."""
    fw = OpenAttack.attack_assist.filter_words.get_default_filter_words('english') + [SEPARATOR_CHAR]
    with no_ssl_verify():
        if name == 'DeepWordBug':
            return OpenAttack.attackers.DeepWordBugAttacker(token_unk=UNK_TEXT)
        if name == 'BERTattack':
            return OpenAttack.attackers.BERTAttacker(filter_words=fw, use_bpe=False, device=device)
        if name == 'PWWS':
            return OpenAttack.attackers.PWWSAttacker(token_unk=UNK_TEXT, lang='english', filter_words=fw)
        if name == 'Genetic':
            return OpenAttack.attackers.GeneticAttacker(lang='english', filter_words=fw)
        if name == 'TextFooler':
            return OpenAttack.attackers.TextFoolerAttacker(token_unk=UNK_TEXT, lang='english', filter_words=fw)
        if name == 'PSO':
            return OpenAttack.attackers.PSOAttacker(lang='english', filter_words=fw)
    raise ValueError(f"Unknown attacker: {name}")


class MixedAttacker(OpenAttack.attackers.ClassificationAttacker):
    def __init__(self, device, pool=MIXED_POOL):
        self.pool = list(pool)
        self.attackers = [bodega_attacker(n, device) for n in self.pool]
        self.choices = []

    def attack(self, victim, input_, goal):
        # OpenAttack calls attack() with the text itself (LimitedAttacker passes it through)
        text = input_ if isinstance(input_, str) else input_["x"]
        k = pick(text, self.pool)
        self.choices.append(self.pool[k])
        return self.attackers[k].attack(victim, input_, goal)
