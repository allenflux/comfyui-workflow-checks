"""Keep the self-contained video examples in sync, without loading weights."""
from pathlib import Path
import json
import unittest

import check


def example(suffix):
    path = Path(__file__).parent / 'examples' / ('Wan-2.1-T2V' + suffix + '.json')
    return json.loads(path.read_text(encoding='utf-8'))


class WanExamples(unittest.TestCase):
    def test_local_video(self):
        case = dict(target='8', output='10', expect={'kind': 'video'})
        for suffix, frames, steps, keep in [('.api', 33, 20, True), ('-smoke.api', 17, 3, False)]:
            graph = example(suffix)
            self.assertEqual(check.validate_graph(case, graph), 'KSampler')
            self.assertEqual(len(graph), 10)
            self.assertNotRegex(json.dumps(graph).lower(), r'dreamina|https?://|base_url|server_endpoint')
            self.assertEqual(graph['7']['inputs']['length'], frames)
            self.assertEqual(graph['8']['inputs']['steps'], steps)
            self.assertEqual(graph['10']['inputs']['format'], 'video/h264-mp4')
            self.assertEqual(graph['10']['inputs']['frame_rate'], 16)
            self.assertIs(graph['10']['inputs']['save_output'], keep)

    def test_interface_matches_api(self):
        ui, api = example('.workflow'), example('.api')
        nodes = {str(n['id']): n for n in ui['nodes']}
        self.assertEqual({k:n['type'] for k,n in nodes.items()},
                         {k:n['class_type'] for k,n in api.items()})
        links = {(str(dst),nodes[str(dst)]['inputs'][idx]['name']):[str(src),slot]
                 for _,src,slot,dst,idx,_ in ui['links']}
        expected = {(key,name):v for key,n in api.items()
                    for name,v in n['inputs'].items() if isinstance(v,list)}
        self.assertEqual(links, expected)
        self.assertEqual(len(links), len(ui['links']))
        for key, n in api.items():
            widgets = nodes[key]['widgets_values']
            literals = {k:v for k,v in n['inputs'].items() if not isinstance(v,list)}
            if isinstance(widgets, dict):
                self.assertEqual({k:widgets[k] for k in literals}, literals)
            else:
                actual = list(widgets)
                if key == '8':
                    self.assertEqual(actual.pop(1),'fixed')
                if key == '3':
                    self.assertEqual(actual.pop(), 'default')
                self.assertEqual(actual, list(literals.values()))
