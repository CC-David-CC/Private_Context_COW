import unittest
from pcc_output import Alphabet, Cursor, from_format, validate_text, pack, unpack


class GrammarTests(unittest.TestCase):
    def setUp(self):
        self.vocab = Alphabet.bytes()
        self.spec = from_format(grammar='root ::= "A" ("B" | "☃")')

    def test_fork_and_split_utf8(self):
        a = Cursor(self.vocab, self.spec)
        self.assertFalse(a.allowed(256))
        a.consume(65)
        b = a.fork()
        saved = a.snapshot()
        b.consume(66)
        self.assertTrue(b.allowed(256))
        self.assertFalse(a.allowed(256))
        other = Cursor.restore(self.vocab, self.spec, saved, [65])
        for i in '☃'.encode():
            self.assertEqual(a.mask(), other.mask())
            a.consume(i)
            other.consume(i)
            other = Cursor.restore(self.vocab, self.spec, other.snapshot(), other.history)
        self.assertTrue(a.allowed(256))
        self.assertFalse(a.allowed(66))
        with self.assertRaises(ValueError):
            Cursor.restore(self.vocab, self.spec, saved, [66])
        with self.assertRaises(ValueError):
            Cursor.restore(self.vocab, from_format(grammar='root ::= "A"'), saved, [65])
        with self.assertRaises(ValueError):
            Cursor.restore(self.vocab, self.spec, saved[:-1]+b'!', [65])

    def test_validation(self):
        schema = dict(type='object',properties={'ok':{'type':'boolean'}},
                      required=['ok'],additionalProperties=False)
        fmt = dict(type='json_schema',json_schema=dict(name='a',schema=schema,strict=True))
        spec = from_format(fmt)
        validate_text(spec,'{"ok":false}')
        for s in ['{"ok":1}', '{"ok":true,"ok":true}', '{}', '{"ok":true} junk','[1]', '{"ok":NaN}']:
            with self.assertRaises(ValueError):
                validate_text(spec,s)
        for body in ['{}','{"x":null}', '{"foo":[1, false]}']:
            validate_text(from_format(dict(type='json_object')),body)
        validate_text(self.spec,'A☃')
        for text in ('A','AC','AB!'):
            with self.assertRaises(ValueError):
                validate_text(self.spec,text)

    def test_closed_schema_and_bounds(self):
        def request(field):
            schema = dict(type='object', properties={'result': field},
                          required=['result'], additionalProperties=False)
            return from_format(dict(type='json_schema', json_schema=dict(
                name='answer', schema=schema, strict=True)))

        spec = request(dict(type='array', minItems=1, maxItems=2,
                            items=dict(type='integer', minimum=0, maximum=3)))
        validate_text(spec, '{"result":[0,3]}')
        for text in ['{"result":[]}', '{"result":[4]}', '{"result":[1],"extra":0}']:
            with self.assertRaises(ValueError):
                validate_text(spec, text)
        for field in [dict(type='string', pattern='.*'), {'$ref': '#'},
                      dict(type='object', properties={}, required=[]),
                      dict(type='array', items={'type':'null'}, maxItems=400001)]:
            with self.assertRaises(ValueError):
                request(field)

    def test_control(self):
        self.assertEqual(unpack(pack(self.spec,'k.tail')),(self.spec,'k.tail'))
        self.assertEqual(unpack('ordinary'),(None,'ordinary'))
        for bad in ['x','not ::= "A"', 'root ::= missing', 'root ::= "a"'+(' '*18000)]:
            with self.assertRaises(ValueError):
                from_format(grammar=bad)
        with self.assertRaises(ValueError):
            from_format({'type':'json_object'},grammar='root ::= "a"')
        with self.assertRaises(ValueError):
            Cursor(self.vocab,self.spec).consume(0)

if __name__=='__main__':
    unittest.main()
