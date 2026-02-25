import numpy as np
import cv2
from feature_detection import computeHarrisValues, detectCorners, computeMOPSDescriptors, computeLocalMaximaHelper,produceMatches
import traceback

from PIL import Image

# Saving and loading cv2 points
def pickle_cv2(arr):
    index = []
    for point in arr:
        temp = (point[0], point[1], point[2], point[3])
        index.append(temp)
    return np.array(index)

def unpickle_cv2(arr):
    index = []
    for point in arr:
        temp = (point[0], point[1], point[2], point[3])
        index.append(temp)
    return np.array(index)

# Functions for testing elementwise correctness
def compare_array(arr1, arr2):
    return np.allclose(arr1,arr2,rtol=1e-3,atol=1e-3)

def compare_cv2_points(pnt1, pnt2):
    if not np.isclose(pnt1[0],pnt2[0],rtol=1e-3,atol=1e-5): return False
    if not np.isclose(pnt1[1],pnt2[1],rtol=1e-3,atol=1e-5): return False
    if not np.isclose(pnt1[2],pnt2[2],rtol=1e-3,atol=1e-5): return False
    if not np.isclose(pnt1[3],pnt2[3],rtol=1e-3,atol=1e-5): return False
    return True

def compare_match(a, b, rtol=1e-6, atol=1e-6):
    """Compare single match tuples (i, j, score)."""
    if int(a[0]) != int(b[0]): return False
    if int(a[1]) != int(b[1]): return False
    return np.isclose(float(a[2]), float(b[2]), rtol=rtol, atol=atol)

# Testing function
def try_this(todo, run, truth, compare, *args, **kargs):
    '''
    Run a function, test the output with compare, and print and error if it doesn't work
    @arg todo (int or str): The Todo number
    @arg run (func): The function to run
    @arg truth (any): The correct output of the function 
    @arg compare (func->bool): Compares the output of the `run` function to truth and provides a boolean if correct
    @arg *args (any): Any arguments that should be passed to `run`
    @arg **kargs (any): Any kargs that should be passed to compare

    @return (int): The amount of things that failed
    '''
    print('Starting test for TODO {}'.format(todo))
    failed = 0
    try:
        output = run(*args)
    except Exception as e:
        traceback.print_exc()
        print("TODO {} threw an exception, see exception above".format(todo))
        return
    if type(output) is list or type(output) is tuple:
        if len(output) == len(truth):
            for i in range(len(output)):
                if not compare(output[i], truth[i], **kargs):
                    print("TODO {} doesn't pass test: {}".format(todo, i))
                    failed+=1
        else:
            print("TODO {} doesn't pass test".format(todo))
    else:
        if not compare(output, truth, **kargs):
            print("TODO {} doesn't pass test".format(todo))
            failed+=1
    return failed


image = np.array(Image.open('resources/triangle1.jpg'))
grayImage = cv2.cvtColor(image.astype(np.float32)/255.0, cv2.COLOR_BGR2GRAY)
def compute_and_save():
    (a,b) = computeHarrisValues(grayImage) # Todo1
    c = computeLocalMaximaHelper(a) # Todo2
    d = detectCorners(a,b) # Todo3
    f = computeMOPSDescriptors(image, d) # Todo4/5
    d_proc = pickle_cv2(d)
    np.savez('resources/arrays',a=a,b=b,c=c,d_proc=d_proc,f=f)
# Uncomment next line to overwrite test data (not recommended)
# compute_and_save()


'''
Load in the numpy arrays which hold results for triangle1.jpg.

These arrays can be accessed using loaded['<letter>']. For example, the
correct output for test 2 is 'c', so to see the correct output for test
2 you can inspect loaded['c'].  Important note: NumPy does not print
the entire array if it is very large --- you must print smaller pieces
(e.g., print repr(loaded['c'][0])).

If your tests fail you should inspect why it failed. In particular,
pay attention to the tolerances used by this testing script. It is
possible that your answer is correct but it barely falls outside the
tolerance range.

This is not the script used by the autograder. 
'''
loaded = np.load('resources/arrays.npz', allow_pickle=True)
d = unpickle_cv2(loaded['d_proc'])

try_this(1, computeHarrisValues, [loaded['a'],loaded['b']], compare_array, grayImage)

try_this(2, computeLocalMaximaHelper, loaded['c'], compare_array, loaded['a'])

try_this(3, detectCorners, d, compare_cv2_points, loaded['a'], loaded['b'])

try_this('4 and/or 5', computeMOPSDescriptors, loaded['f'], compare_array, image, d)
out = computeMOPSDescriptors(image, d)
print("max abs diff:", np.max(np.abs(out - loaded['f'])))
print("mean abs diff:", np.mean(np.abs(out - loaded['f'])))
print("first row diff:", np.max(np.abs(out[0] - loaded['f'][0])))

print("\n====================")
print("Tests for TODO 6 (produceMatches)")
print("====================")

def compare_match(a, b, rtol=1e-6, atol=1e-6):
    if int(a[0]) != int(b[0]): return False
    if int(a[1]) != int(b[1]): return False
    return np.isclose(float(a[2]), float(b[2]), rtol=rtol, atol=atol)

# ---- Test 6a: basic ratio test correctness ----
desc1 = np.array([
    [0., 0.],
    [10., 10.]
], dtype=np.float32)

desc2 = np.array([
    [0., 0.],
    [1., 1.],
    [10., 10.]
], dtype=np.float32)

truth6a = [
    (0, 0, 1.0/2.0),
    (1, 2, 1.0/162.0)
]
try_this("6a", produceMatches, truth6a, compare_match, desc1, desc2)

# ---- Test 6b: less than two features in image2 => score should be 0 ----
desc1_b = np.array([[0., 0.], [1., 1.]], dtype=np.float32)
desc2_b = np.array([[0., 0.]], dtype=np.float32)

truth6b = [
    (0, 0, 0.0),
    (1, 0, 0.0)
]
try_this("6b", produceMatches, truth6b, compare_match, desc1_b, desc2_b)

# ---- Test 6c: empty input edge case ----
desc1_c = np.zeros((0, 2), dtype=np.float32)
desc2_c = np.array([[0., 0.]], dtype=np.float32)

truth6c = []
try_this("6c", produceMatches, truth6c, compare_match, desc1_c, desc2_c)

# ---- Test 6d: verifies "two best" selection is correct ----
desc1_d = np.array([[0., 0.]], dtype=np.float32)
desc2_d = np.array([
    [5., 0.],   # SSD=25
    [3., 0.],   # SSD=9  (best)
    [4., 0.],   # SSD=16 (second best)
], dtype=np.float32)

truth6d = [(0, 1, 9.0/16.0)]
try_this("6d", produceMatches, truth6d, compare_match, desc1_d, desc2_d)