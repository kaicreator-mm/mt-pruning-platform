import hashlib,threading,time,unittest
from fresh_authority import read_pins,MAX_READERS
def sha(s):return hashlib.sha256(s.encode()).hexdigest()
class Tests(unittest.TestCase):
    def test_exact_coverage_and_concurrency(self):
        pins={str(i):sha(str(i)) for i in range(1,17)}
        lock=threading.Lock();active=0;peak=0;seen=[]
        def api(path):
            nonlocal active,peak
            k=path.rsplit('/',1)[-1]
            with lock:active+=1;peak=max(peak,active);seen.append(k)
            time.sleep(.025)
            with lock:active-=1
            return dict(id=int(k),body=k,issue_url='https://api.github.com/repos/kaicreator-mm/mt-pruning-platform/issues/127')
        result=read_pins(api,sha,pins)
        self.assertEqual(set(result),set(pins));self.assertCountEqual(seen,pins)
        self.assertGreater(peak,1);self.assertLessEqual(peak,MAX_READERS)
    def test_bad_or_unavailable_fails_closed(self):
        pins={'1':sha('1')}
        valid=dict(id=1,body='1',issue_url='https://api.github.com/repos/kaicreator-mm/mt-pruning-platform/issues/127')
        for patch in [dict(id=2),dict(body='changed'),dict(issue_url='https://api.github.com/repos/other/repo/issues/127')]:
            with self.assertRaises(ValueError):read_pins(lambda p:dict(valid,**patch),sha,pins)
        def unavailable(p):raise TimeoutError('TLS')
        with self.assertRaises(TimeoutError):read_pins(unavailable,sha,pins)
    def test_no_cache(self):
        calls=[]
        def api(path):
            calls.append(path)
            return dict(id=1,body='1',issue_url='https://api.github.com/repos/kaicreator-mm/mt-pruning-platform/issues/127')
        for i in range(2):read_pins(api,sha,{'1':sha('1')})
        self.assertEqual(calls,['issues/comments/1']*2)
    def test_historical_pin_wrong_issue(self):
        with self.assertRaises(ValueError):
            read_pins(lambda p:dict(id=7552719856,body='fixture',issue_url='https://api.github.com/repos/kaicreator-mm/mt-pruning-platform/issues/127'),sha,{'7552719856':sha('fixture')})
if __name__=='__main__':unittest.main()

