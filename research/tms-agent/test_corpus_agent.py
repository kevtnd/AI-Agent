import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock

from corpus_agent import Source, parse_page, plan, safe_url


class CollectorTests(unittest.TestCase):
    def test_author_quote_and_topics_are_separate(self):
        raw = b'''<title>TMS</title><div id="post123"><a class="username">eelfranz</a>
        <span class="postcount">#6</span><time datetime="2011-04-25">date</time>
        <div class="post_body"><blockquote>MACD is required</blockquote>
        TDI cross entry; exit near resistance.<a href="/attachment.php?id=4">code.mq4</a></div></div>'''
        p = parse_page(raw, 'https://www.forexfactory.com/thread/1?page=1', {'id':1,'owner':'eelfranz'})[0]
        self.assertEqual(p['author'], 'eelfranz')
        self.assertEqual(p['post_number'],6)
        self.assertNotIn('macd', p['topics'])
        self.assertEqual(len(p['quotes']),1)
        self.assertEqual(p['lane'],'big_e_original')
        self.assertEqual(p['assets'][0]['review_status'],'not_inspected')

    def test_challenge_or_unknown_markup_never_counts_as_downloaded(self):
        for raw in (b'<title>Just a moment</title>',b'<html>Login required</html>'):
            with self.assertRaises(ValueError):
                parse_page(raw, 'https://www.forexfactory.com/thread/1', {'id':1,'owner':'x'})

    def test_blocked_page_does_not_block_forward_queue(self):
        cfg={'threads':[{'id':1,'max_page':4,'priority_pages':[]}],
             'max_pages_per_run':3,'retry_fraction':.1}
        state={'pages':{'1:1':{'status':'blocked','next_retry_epoch':100},
                        '1:2':{'status':'parsed'}}}
        self.assertEqual([i[2] for i in plan(cfg,state,0)],[3,4])
        self.assertEqual([i[2] for i in plan(cfg,state,101)],[3,4,1])

    def test_source_refuses_disallowed_robots(self):
        session=Mock();session.get.return_value.status_code=200
        session.get.return_value.text='User-agent: *\nDisallow: /thread/'
        source=Source(session);source._pace=lambda:None
        code,_,error,_=source.get('https://www.forexfactory.com/thread/1')
        self.assertEqual((code,error),(403,'robots_disallowed'))
        self.assertEqual(session.get.call_count,1)

    def test_do_not_follow_untrusted_asset_hosts(self):
        self.assertFalse(safe_url('https://evil.example/a.mq4'))
        self.assertFalse(safe_url('https://user:pass@www.forexfactory.com/thread/1'))
        self.assertTrue(safe_url('https://assets.faireconomy.media/a.mq4'))


if __name__=='__main__':unittest.main()
