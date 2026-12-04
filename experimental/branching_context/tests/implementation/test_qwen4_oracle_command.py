"""Keep the native oracle's positional output ahead of pinned profile options."""

import json
from pathlib import Path
import subprocess
import unittest
from unittest.mock import patch

from context_time_travel import strata_backend


class Qwen4OracleCommandTests(unittest.TestCase):
    def test_output_path_precedes_pinned_cache_and_adapter_options(self):
        base=['strata-branch','--qwen4-logits','checkpoint','model.plan']
        arms=([], ['--nvfp4-kv','--fp8-indexer'], ['--head-lora','adapter.gguf','f'*64])
        for options in arms:
            with self.subTest(options=options):
                execution=dict(generated_operator='direct-decode',oracle_command=base+options,capacity=10,GPU=[0])

                def write_logits(command,**kwargs):
                    self.assertEqual(command[:4],base)
                    self.assertEqual(command[5:],options+['--last','--gpu','0','5','123'])
                    logits=Path(command[4]);self.assertEqual(logits.suffix,'.f32')
                    logits.write_bytes(bytes(248320*4))
                    work=dict(forward_tokens=2,consumed=2,position_max=1,logits_bytes=248320*4)
                    return subprocess.CompletedProcess(command,0,json.dumps(work).encode(),b'')

                with (patch.object(strata_backend,'_validate_execution'),
                      patch.object(strata_backend,'_validate_model'),
                      patch.object(strata_backend.subprocess,'run',side_effect=write_logits)):
                    oracle=strata_backend.StrataFreshOracle({'execution':execution})
                    self.addCleanup(oracle.close)
                    self.assertEqual(len(oracle.forward([5,123])),248320)
                    self.assertEqual(oracle.tokens_computed,2)


if __name__=='__main__':
    unittest.main()
