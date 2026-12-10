"""Offline regressions for the same tree and shaper requests shipped in ReFold.

Run with unittest or pytest. Every HTTP request and .env read is mocked.
"""
from contextlib import contextmanager
from io import BytesIO
import json
import os
from pathlib import Path
import sys
import tempfile
import time
import unittest
from unittest.mock import patch

HERE = Path(__file__).resolve().parents[1]
ENGINE = HERE / 'engine' if (HERE / 'engine' / 'boxpleat').is_dir() else HERE
sys.path.insert(0, str(ENGINE))

from boxpleat import prompt_tree
from boxpleat import shaper_vlm_client as client


CASES = (
    ('openai', 'gpt-6.2-sol', False),
    ('openai', 'gpt-6.2-astra', False),
    ('openai', 'gpt-6.2-sol-2026-12-10', False),
    ('openai', 'gpt-6.2-astra-2026-12-10', False),
    ('openai', 'gpt-5', False),
    ('openai', 'gpt-4o', True),
    ('nebius', client.DEFAULT_MODEL, True),
    ('nebius', 'nvidia/Nemotron-3.5-Super-VL', True),
    ('openrouter', 'openai/gpt-6.2-sol', True),
)


def proposal(length=1):
    return dict(tree=dict(name='Branch', category='abstract', root='base', children=[
        dict(name='trunk', start='base', end='tip', length=length,
             azimuth_angle=90, elevation_angle=0)]),
        requested_parts=[dict(prompt_quote='trunk', count=1, branch_groups=[['trunk']])],
        unrepresented_parts=[])


class ModelRequests(unittest.TestCase):
    @contextmanager
    def provider(self, provider, model, replies):
        sent = []
        env = dict(SHAPER_VLM_PROVIDER=provider, SHAPER_VLM_MODEL=model,
                   SHAPER_VLM_MAX_TOKENS='1234', NEBIUS_API_KEY='mock-nebius',
                   OPENAI_API_KEY='mock-openai', OPENROUTER_API_KEY='mock-router')

        def respond(request, **kwargs):
            index = len(sent)
            self.assertLess(index, len(replies), 'Unexpected extra provider call')
            sent.append(json.loads(request.data))
            envelope = dict(model=model, choices=[dict(finish_reason='stop',
                message=dict(content=json.dumps(replies[index])))])
            return BytesIO(json.dumps(envelope).encode())

        with patch.dict(os.environ, env, clear=True), patch.object(client, '_load_env'), \
                patch.object(client.urllib.request, 'urlopen', side_effect=respond):
            yield sent
        self.assertEqual(len(sent), len(replies))

    def assert_payload(self, body, provider, model, temperature):
        self.assertEqual(body['model'], model)
        self.assertEqual('temperature' in body, temperature)
        if temperature:
            self.assertEqual(body['temperature'], 0)
        token_key = 'max_completion_tokens' if provider == 'openai' else 'max_tokens'
        self.assertEqual(body[token_key], 1234)
        other_key = 'max_tokens' if provider == 'openai' else 'max_completion_tokens'
        self.assertNotIn(other_key, body)
        self.assertEqual(body['response_format'], {'type': 'json_object'})
        if 'nemotron' in model.lower():
            self.assertEqual(body['chat_template_kwargs'], {'enable_thinking': False})
        else:
            self.assertNotIn('chat_template_kwargs', body)

    def test_multimodal_shaper_requests(self):
        for provider, model, temperature in CASES:
            with self.subTest(provider=provider, model=model), tempfile.TemporaryDirectory() as tmp:
                image = Path(tmp) / 'current.png'
                image.write_bytes(b'\x89PNG\r\n\x1a\nmock-image')
                decision = dict(action='stop', tool=None, arguments={}, pose_score=6)
                with self.provider(provider, model, [decision]) as sent:
                    result = client.choose_action(task='A trunk.', tree=proposal()['tree'], catalog=[],
                        state={}, history=[], images=[image], remaining_steps=0,
                        deadline=time.monotonic() + 20)
                self.assertEqual(result['_model'], model)
                self.assert_payload(sent[0], provider, model, temperature)
                self.assertTrue(sent[0]['messages'][1]['content'][-1]['image_url']['url'].startswith(
                    'data:image/png;base64,'))

    def test_initial_tree_artifact_matches_the_wire(self):
        for provider, model, temperature in CASES:
            with self.subTest(provider=provider, model=model), tempfile.TemporaryDirectory() as tmp:
                output = Path(tmp) / 'generation'
                with self.provider(provider, model, [proposal()]) as sent:
                    tree = prompt_tree.generate_prompt_tree('A trunk.', grid=24, grid_scale=1,
                        deadline=time.monotonic() + 20, output=output)
                self.assertEqual(json.loads(tree.read_text()), proposal()['tree'])
                self.assert_payload(sent[0], provider, model, temperature)
                self.assertEqual(json.loads((output / 'request.json').read_text()), sent[0])

    def test_corrective_tree_artifact_matches_the_wire(self):
        for provider, model, temperature in CASES:
            with self.subTest(provider=provider, model=model), tempfile.TemporaryDirectory() as tmp:
                output = Path(tmp) / 'generation'
                with self.provider(provider, model, [proposal(1.23), proposal()]) as sent:
                    prompt_tree.generate_prompt_tree('A trunk.', grid=24, grid_scale=1,
                        deadline=time.monotonic() + 20, output=output)
                for artifact, body in zip(('request.json', 'correction-request.json'), sent):
                    self.assert_payload(body, provider, model, temperature)
                    self.assertEqual(json.loads((output / artifact).read_text()), body)
                self.assertEqual(len(sent[1]['messages']), 4)


if __name__ == '__main__':
    unittest.main()
