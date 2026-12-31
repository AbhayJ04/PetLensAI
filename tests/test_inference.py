import unittest
import numpy as np
from PIL import Image
from inference import gate, decide, prepare
class GateTests(unittest.TestCase):
    def scores(self, idx, p=.9):
        x=np.zeros(1000); x[idx]=p; x[999]=1-p; return x
    def test_dog(self): self.assertEqual(gate(self.scores(151))[0],'Dog')
    def test_cat(self): self.assertEqual(gate(self.scores(281))[0],'Cat')
    def test_other(self): self.assertEqual(gate(self.scores(400))[0],'Unknown')
    def test_low_evidence(self): self.assertEqual(gate(self.scores(281,.4))[0],'Unknown')
    def test_disagreement(self): self.assertEqual(decide(self.scores(281),.95)[0],'Unknown')
    def test_agreement(self): self.assertEqual(decide(self.scores(281),.05)[0],'Cat')
    def test_uncertain(self): self.assertEqual(decide(self.scores(151),.6)[0],'Unknown')
    def test_shape(self): self.assertEqual(prepare(Image.new('L',(40,50))).shape,(1,224,224,3))
if __name__=='__main__': unittest.main()
