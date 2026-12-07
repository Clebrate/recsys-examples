import unittest
from collections import deque

from plans import batch_segments, chunks, choose_request, admit_request


def normalized(segs):
    """Merge adjacent ranges only when they have the same remote-to-local mapping."""
    out=[]
    for r,l,n,_ in sorted(segs,key=lambda s:s[1]):
        if out and out[-1][0]+out[-1][2]==r and out[-1][1]+out[-1][2]==l:
            out[-1][2]+=n
        else: out.append([r,l,n])
    return out


class Plans(unittest.TestCase):
    def test_two_nics_cover_exactly_the_original_bytes(self):
        for B in (1,8):
            for L in (512,4096,16384,32768):
                full,_,_=batch_segments(B,L,256,8,2048)
                a,_,_=batch_segments(B,L,256,8,2048,0,4)
                b,_,_=batch_segments(B,L,256,8,2048,1,4)
                self.assertEqual(normalized(full),normalized(a+b))
                self.assertEqual(sum(s[2] for s in a),sum(s[2] for s in b))

    def test_chunking_preserves_ranges_and_quantum(self):
        segs=[[1000,2000,104,0],[5000,9000,72,0],[10000,20000,256,0]]
        for q in (8,32,64,128):
            jobs=chunks(segs,q)
            self.assertEqual(normalized(segs),normalized([s for job in jobs for s in job]))
            self.assertTrue(all(sum(s[2] for s in job)<=q for job in jobs))

    def test_age_protection_selects_oldest_only_after_threshold(self):
        new={'arrival':0.04}; old={'arrival':0.0}
        active=deque([new,old])
        self.assertIs(choose_request(active,'round_robin',0.1,0.05),new)
        self.assertIs(choose_request(active,'aged_round_robin',0.049,0.05),new)
        self.assertIs(choose_request(active,'aged_round_robin',0.1,0.05),old)

    def test_admission_preserves_four_short_slots_at_long_capacity(self):
        long={'id':0,'L':16384}; short={'id':1,'L':512}
        q=deque([long,short])
        self.assertIs(admit_request(q,4,12,12),short)
        self.assertEqual(list(q),[long])
        self.assertIsNone(admit_request(q,4,12,12))
        self.assertIs(admit_request(q,5,11,12),long)
        self.assertIsNone(admit_request(deque([short]),0,0,12))

    def test_short_preemption_retains_fifo_among_long_requests(self):
        older={'id':0,'L':16384,'arrival':0.0}
        newer={'id':1,'L':16384,'arrival':0.01}
        short={'id':2,'L':512,'arrival':0.02}
        self.assertIs(choose_request(deque([newer,older,short]),'short_first',0.03,0.05),short)
        self.assertIs(choose_request(deque([newer,older]),'short_first',0.03,0.05),older)


if __name__=='__main__': unittest.main()
