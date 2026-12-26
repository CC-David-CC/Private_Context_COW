"""Admission before decoding and compatibility when changing vision workers."""
import unittest

from context_time_travel.vision_policy import (
    ImageBudget, MAX_BODY_BYTES, MAX_DECODED_BYTES, MAX_IMAGE_BYTES, MAX_REQUEST_PIXELS,
    image_policy, output_room, validate_catalog,
)


class VisionPolicyTests(unittest.TestCase):
    def test_same_rules_for_both_catalog_shapes(self):
        a=dict(vision=True, context_tokens=1024, image_policy=image_policy())
        b=dict(vision=True, native_context_tokens=2048, image_policy=image_policy())
        models=[dict(id='a',webos=a),dict(id='b',worker_group=b)]
        self.assertEqual(validate_catalog(models),['a','b'])
        b['image_policy']['max_tokens_per_image']-=1
        with self.assertRaisesRegex(ValueError,'b has'):
            validate_catalog(models)
        b['maintenance']=True
        self.assertEqual(validate_catalog(models),['a'])

    def test_count_does_not_substitute_for_prompt_room(self):
        budget=ImageBudget()
        for _ in range(257):
            budget.add(73,1,1)
        self.assertEqual(budget.pixels,257)
        self.assertEqual(output_room(513,64,520),7)
        with self.assertRaises(ValueError):
            output_room(520,1,520)

    def test_repeated_placements_include_base64_expansion(self):
        budget=ImageBudget()
        size=MAX_IMAGE_BYTES
        for _ in range(MAX_BODY_BYTES//(4*((size+2)//3))):
            budget.add(size,1,1)
        with self.assertRaisesRegex(ValueError,'Base64'):
            budget.add(size,1,1)

    def test_pixel_and_padded_memory_budgets_are_independent(self):
        budget=ImageBudget()
        for _ in range(MAX_REQUEST_PIXELS//16_000_000):
            budget.add(100,4000,4000)
        with self.assertRaisesRegex(ValueError,'megapixel'):
            budget.add(100,1,1)
        budget=ImageBudget()
        for _ in range(MAX_DECODED_BYTES//(4*32*16384)):
            budget.add(100,1,16384)
        with self.assertRaisesRegex(ValueError,'memory'):
            budget.add(100,1,1)
