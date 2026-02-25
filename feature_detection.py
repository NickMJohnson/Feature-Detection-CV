import math
from pyexpat import features
import cv2
import numpy as np
import scipy
from scipy import ndimage, spatial

## HELPER FUNCTIONS FOR TRANSFORMATIONS - OPTIONAL TO USE ######

def get_rot_mx(angle):
    '''
    Input:
        angle -- Rotation angle in radians
    Output:
        A 3x3 numpy array representing 2D rotations.
    '''
    return np.array([
        [np.cos(angle), np.sin(angle), 0],
        [-np.sin(angle), np.cos(angle), 0],
        [0, 0, 1]
    ])

def get_trans_mx(trans_vec):
    '''
    Input:
        trans_vec -- Translation vector represented by an 1D numpy array with 2
        elements
    Output:
        A 3x3 numpy array representing 2D translation.
    '''
    assert trans_vec.ndim == 1
    assert trans_vec.shape[0] == 2

    return np.array([
        [1, 0, trans_vec[0]],
        [0, 1, trans_vec[1]],
        [0, 0, 1]
    ])

def get_scale_mx(s_x, s_y):
    '''
    Input:
        s_x -- Scaling along the x axis
        s_y -- Scaling along the y axis
    Output:
        A 3x3 numpy array representing 2D scaling.
    '''
    return np.array([
        [s_x, 0, 0],
        [0, s_y, 0],
        [0, 0, 1]
    ])


## Helper functions ############################################################

def inbounds(shape, indices):
    '''
        Input:
            shape -- int tuple containing the shape of the array
            indices -- int list containing the indices we are trying 
                       to access within the array
        Output:
            True/False, depending on whether the indices are within the bounds of 
            the array with the given shape
    '''
    assert len(shape) == len(indices)
    for i, ind in enumerate(indices):
        if ind < 0 or ind >= shape[i]:
            return False
    return True


## Compute Harris Values ############################################################

def computeHarrisValues(srcImage):
        '''
        Input:
            srcImage -- Grayscale input image in a numpy array with
                        values in [0, 1]. The dimensions are (rows, cols).
        Output:
            harrisImage -- numpy array containing the Harris score at
                           each pixel.
            orientationImage -- numpy array containing the orientation of the
                                gradient at each pixel in degrees.
        '''
        height, width = srcImage.shape[:2]

        harrisImage = np.zeros(srcImage.shape[:2])
        orientationImage = np.zeros(srcImage.shape[:2])

        # TODO 1: Compute the harris corner strength for 'srcImage' at
        # each pixel and store in 'harrisImage'. Also compute an 
        # orientation for each pixel and store it in 'orientationImage.'
        # TODO-BLOCK-BEGIN


        # Gradients (3x3 Sobel), repeat border values
        Ix = ndimage.sobel(srcImage, axis=1, mode='nearest')  # x-derivative (cols)
        Iy = ndimage.sobel(srcImage, axis=0, mode='nearest')  # y-derivative (rows)

        # Orientation in degrees: 0 points right, CCW positive
        orientationImage = np.degrees(np.arctan2(Iy, Ix)).astype(np.float32)

        # Harris matrix components with circularly symmetric weights:
        # use Gaussian filtering (effectively weighting local neighborhood)
        Ixx = ndimage.gaussian_filter(Ix * Ix, sigma=0.5, mode='nearest')
        Iyy = ndimage.gaussian_filter(Iy * Iy, sigma=0.5, mode='nearest')
        IIxy = ndimage.gaussian_filter(Ix * Iy, sigma=0.5, mode='nearest')

        # Corner strength: det(H) - 0.1 * trace(H)^2
        detH = Ixx * Iyy - IIxy * IIxy
        traceH = Ixx + Iyy
        harrisImage = (detH - 0.1 * (traceH ** 2)).astype(np.float32)

        # TODO-BLOCK-END

        return harrisImage, orientationImage


## Compute Corners From Harris Values ############################################################


def computeLocalMaximaHelper(harrisImage):
        '''
        Input:
            harrisImage -- numpy array containing the Harris score at
                           each pixel.
        Output:
            destImage -- numpy array containing True/False at
                         each pixel, depending on whether
                         the pixel value is the local maxima in
                         its 7x7 neighborhood.
        '''
        destImage = np.zeros_like(harrisImage, dtype=bool)

        # TODO 2: Compute the local maxima image
        # TODO-BLOCK-BEGIN


        # 7x7 local maximum filter; outside treated as -inf so borders aren't promoted
        max_response = scipy.ndimage.maximum_filter(
        harrisImage,
        size=7,
        mode='nearest'
    )

        destImage = (harrisImage == max_response)


        # TODO-BLOCK-END

        return destImage


def detectCorners(harrisImage, orientationImage):
        '''
        Input:
            harrisImage -- numpy array containing the Harris score at
                           each pixel.
            orientationImage -- numpy array containing the orientation of the
                                gradient at each pixel in degrees.
        Output:
            features -- list of all detected features. Entries should 
            take the following form:
            (x-coord, y-coord, angle of gradient, the detector response)
            
            x-coord: x coordinate in the image
            y-coord: y coordinate in the image
            angle of the gradient: angle of the gradient in degrees
            the detector response: the Harris score of the Harris detector at this point
        '''
        height, width = harrisImage.shape[:2]
        features = []

        # TODO 3: Select the strongest keypoints in a 7 x 7 area, according to
        # the corner strength function. Once local maxima are identified then 
        # construct the corresponding corner tuple of each local maxima.
        # Return features, a list of all such features.
        # TODO-BLOCK-BEGIN

        is_max = computeLocalMaximaHelper(harrisImage)

        ys, xs = np.where(is_max)

        for y, x in zip(ys, xs):
            features.append(
                (x,
                y,
                orientationImage[y, x],
                harrisImage[y, x])
            )

        return features
        # TODO-BLOCK-END



## Compute MOPS Descriptors ############################################################
def computeMOPSDescriptors(image, features):
    """"
    Input:
        image -- Grayscale input image in a numpy array with
                values in [0, 1]. The dimensions are (rows, cols).
        features -- the detected features, we have to compute the feature
                    descriptors at the specified coordinates
    Output:
        desc -- K x W^2 numpy array, where K is the number of features
                and W is the window size
    """
    image = image.astype(np.float32)
    image /= 255.
    # This image represents the window around the feature you need to
    # compute to store as the feature descriptor (row-major)
    windowSize = 8
    desc = np.zeros((len(features), windowSize * windowSize))
    grayImage = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    grayImage = ndimage.gaussian_filter(grayImage, 0.5)

    for i, f in enumerate(features):
        transMx = np.zeros((2, 3))

        # TODO 4: Compute the transform as described by the feature
        # location/orientation and store in 'transMx.' You will need
        # to compute the transform from each pixel in the 40x40 rotated
        # window surrounding the feature to the appropriate pixels in
        # the 8x8 feature descriptor image. 'transformations.py' has
        # helper functions that might be useful
        # Note: use grayImage to compute features on, not the input image
        # TODO-BLOCK-BEGIN
        
       # unpack feature (they are stored as x, y, angle, scale)
        x, y, angle, _ = f
        theta = math.radians(angle)

        # 1️ Move descriptor center to origin
        T1 = get_trans_mx(np.array([-x,
                                    -y]))

        # 2️ Scale 8x8 → 40x40
        scale = 40.0 / windowSize
        S = get_scale_mx(1/scale, 1/scale)

        # 3️ Rotate
        R = get_rot_mx(theta)

        # 4️ Translate to feature location
        T2 = get_trans_mx(np.array([4, 4]))

        # Combine (RIGHT TO LEFT application)
        M = T2 @ S @ R @ T1

        transMx = M[:2, :]

        # TODO-BLOCK-END

        # Call the warp affine function to do the mapping
        # It expects a 2x3 matrix
        destImage = cv2.warpAffine(grayImage, transMx,
            (windowSize, windowSize), flags=cv2.INTER_LINEAR)

        # TODO 5: Normalize the descriptor to have zero mean and unit
        # variance. If the variance is negligibly small (which we
        # define as less than 1e-10) then set the descriptor
        # vector to zero. Lastly, write the vector to desc.
        # TODO-BLOCK-BEGIN
        #flatten into length 64 vector
        patch = destImage.flatten()

        mean = np.mean(patch)
        std = np.std(patch)

        if (std*std) < 1e-10:
            vec = np.zeros_like(patch)
        else:
            vec = (patch - mean) / std
        desc[i,:] = vec
        # TODO-BLOCK-END

    return desc


## Compute Matches ############################################################
def produceMatches(desc_img1, desc_img2):
    """
    Input:
        desc_img1 -- corresponding set of MOPS descriptors for image 1
        desc_img2 -- corresponding set of MOPS descriptors for image 2

    Output:
        matches -- list of all matches. Entries should 
        take the following form:
        (index_img1, index_img2, score)

        index_img1: the index in corners_img1 and desc_img1 that is being matched
        index_img2: the index in corners_img2 and desc_img2 that is being matched
        score: the scalar difference between the points as defined
                    via the ratio test
    """
    matches = []
    assert desc_img1.ndim == 2
    assert desc_img2.ndim == 2
    assert desc_img1.shape[1] == desc_img2.shape[1]

    if desc_img1.shape[0] == 0 or desc_img2.shape[0] == 0:
        return []

    # TODO 6: Perform ratio feature matching.
    # This uses the ratio of the SSD distance of the two best matches
    # and matches a feature in the first image with the closest feature in the
    # second image. If the SSD distance is negligibly small, in this case less 
    # than 1e-5, then set the distance to 1. If there are less than two features,
    # set the distance to 0.
    # Note: multiple features from the first image may match the same
    # feature in the second image.
    # TODO-BLOCK-BEGIN

    # Cssd between every descriptor in img1 and every descriptor in img2
    D = spatial.distance.cdist(desc_img1, desc_img2, metric='sqeuclidean')  # shape (N, M)

    N, M = D.shape

    for i in range(N):
        # If there are fewer than 2 descriptors in image 2, ratio test isn't defined
        if M < 2:
            best_j = int(np.argmin(D[i]))  
            matches.append((i, best_j, 0.0))
            continue

        # Find indices of the best and second-best matches small ssd
        two = np.argpartition(D[i], 2)[:2]   
        j1, j2 = int(two[0]), int(two[1])
        d1, d2 = float(D[i, j1]), float(D[i, j2])


        if d2 < d1:
            j1, j2 = j2, j1
            d1, d2 = d2, d1

        # Handle negligibly small best sssd
        if d1 < 1e-5:
            d1 = 1.0

        # Ratio score
        score = d1 / d2
        matches.append((i, j1, float(score)))
    # TODO-BLOCK-END

    return matches




