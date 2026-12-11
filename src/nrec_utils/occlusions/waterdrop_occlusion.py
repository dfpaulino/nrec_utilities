import numpy as np
import cv2
import matplotlib.pyplot as plt
import os
from numpy.random import Generator, PCG64
from nrec_utils.occlusions.occlusion_base import OcclusionBase


BIT_DEPTH = 255
IMG_SIZE_Y = 480
IMG_SIZE_X = 720
GRID_NUMBER_Y = 10
GRID_NUMBER_X = 10

W_ROW_IDX_1D = np.arange(0,GRID_NUMBER_Y,1,dtype=int)
W_COL_IDX_1D = np.arange(0,GRID_NUMBER_X,1,dtype=int)


###################################
# to tune
DROP_SIGMAS = (3.0, 5.0, 7.0) # blur sigma: outer ring -> core (continuously interpolated)
DROPS_SIZESPREAD_MEAN_NOE = 10
DROPS_AVG_SIZE_SCALER =0.15
MAX_ALPHA_BLEND=0.9 # not used
#################################
RIM_REDUCTION=0.2
FINAL_SIGMA=1.5
DROP_INNER_THR=0.1
BLUR_LAYER_ON = 1


w = np.int64(np.zeros([GRID_NUMBER_Y,GRID_NUMBER_X]))
w_row_idx_start = int(IMG_SIZE_Y/GRID_NUMBER_Y)*W_ROW_IDX_1D
w_row_idx_finish = int(IMG_SIZE_Y/GRID_NUMBER_Y)*(W_ROW_IDX_1D+1)
w_col_idx_start = int(IMG_SIZE_X/GRID_NUMBER_X)*W_COL_IDX_1D
w_col_idx_finish = int(IMG_SIZE_X/GRID_NUMBER_X)*(W_COL_IDX_1D+1)
w_row_2didx_start = np.transpose(np.tile(w_row_idx_start, (GRID_NUMBER_X,1)))
w_col_2didx_start = np.tile(w_col_idx_start, (GRID_NUMBER_Y,1))



def zoomRot(img, a, b, omega):
    """
    Rotate img by omega and scale x and y by factor of a and b
    Input
        img: np.ndarray
        a: scale factor x
        b: scale factor y
        omega: rotation angle
    """
    if len(img.shape)==2:
        rows,cols = img.shape
    else:
        rows,cols,_ = img.shape
    
    M = cv2.getRotationMatrix2D((cols/2, rows/2),omega,1)
    rot = cv2.warpAffine(img,M,(cols, rows))

    if a <= 0:
        a = 1
    
    if b <= 0:
        b = 1

    resRot = cv2.resize(rot, None, fx=a, fy=b, interpolation = cv2.INTER_CUBIC)
    
    return resRot


def randomPatch(w_row_2didx_start,w_col_2didx_start,random_seed=42,patch_scaler=DROPS_AVG_SIZE_SCALER):
    """
    Pick one random patch (drop) per grid cell: its center, scale and rotation.

    The center is a random pixel inside each cell, so every cell gets exactly
    one patch. The x and y scales are drawn separately as
    Poisson(DROPS_SIZESPREAD_MEAN_NOE) / DROPS_SIZESPREAD_MEAN_NOE * patch_scaler,
    so on average they equal patch_scaler and the patch is stretched.

    Input
        w_row_2didx_start: (GRID_NUMBER_Y, GRID_NUMBER_X) start row index of each cell
        w_col_2didx_start: (GRID_NUMBER_Y, GRID_NUMBER_X) start col index of each cell
        patch_scaler: patch scaler

    Output (all (GRID_NUMBER_Y, GRID_NUMBER_X))
        patch_center_row_idx: center row (y) of the patch in the image, int32
        patch_center_col_idx: center col (x) of the patch in the image, int32
        patch_scale_x: scale factor in x, float32
        patch_scale_y: scale factor in y, float32
        patch_size_orient: rotation in degrees, 0-359, int32
    """
    rng = np.random.default_rng(seed=random_seed)
    # 1 patch per grid
    # get random patch position relative to a grid shape
    #patch_center_row_relatidx = np.int32(np.random.rand(GRID_NUMBER_Y, GRID_NUMBER_X)*IMG_SIZE_Y/GRID_NUMBER_Y)
    #patch_center_col_relatidx = np.int32(np.random.rand(GRID_NUMBER_Y, GRID_NUMBER_X)*IMG_SIZE_X/GRID_NUMBER_X)
    patch_center_row_relatidx = np.int32(rng.random((GRID_NUMBER_Y, GRID_NUMBER_X))*IMG_SIZE_Y/GRID_NUMBER_Y)
    patch_center_col_relatidx = np.int32(rng.random((GRID_NUMBER_Y, GRID_NUMBER_X))*IMG_SIZE_X/GRID_NUMBER_X)
        
    patch_center_row_idx = patch_center_row_relatidx + w_row_2didx_start
    patch_center_col_idx = patch_center_col_relatidx + w_col_2didx_start

    # get random patch size and shape
    patch_size_shape = rng.poisson(lam = DROPS_SIZESPREAD_MEAN_NOE, size = (GRID_NUMBER_Y,GRID_NUMBER_X,2))/DROPS_SIZESPREAD_MEAN_NOE*patch_scaler
    patch_size_orient = np.int32(rng.random((GRID_NUMBER_Y, GRID_NUMBER_X))*360)
    patch_scale_x = np.float32(patch_size_shape[:,:,1])
    patch_scale_y = np.float32(patch_size_shape[:,:,0])

    return patch_center_row_idx, patch_center_col_idx, patch_scale_x, patch_scale_y, patch_size_orient

def clipPatchWithinImg(halfMaskWidth,halfMaskHeight,patchCenterinImgX,patchCenterinImgY):
    """
    Work out which part of each patch falls inside the image, so the patch can
    be pasted without going past the image edges.

    A patch is 2*halfMaskWidth x 2*halfMaskHeight, centered at
    (patchCenterinImgX, patchCenterinImgY). The image area and the patch area
    returned are always the same size, so they can be used together:
        img[topleft_ROW:bottomright_ROW, topleft_COL:bottomright_COL]
        patch[topleft_row:bottomright_row, topleft_col:bottomright_col]
    Works with scalars or with (GRID_NUMBER_Y, GRID_NUMBER_X) arrays.

    Input
        halfMaskWidth: half the patch width (x)
        halfMaskHeight: half the patch height (y)
        patchCenterinImgX: patch center col (x) in the image
        patchCenterinImgY: patch center row (y) in the image

    Output (bottom-right values are exclusive, for use as slice ends)
        topleft_ROW, topleft_COL, bottomright_ROW, bottomright_COL:
            area in image coordinates (UPPERCASE)
        topleft_row, topleft_col, bottomright_row, bottomright_col:
            the matching area in patch coordinates (lowercase)
    """
        
    # Calculate the boundary of the noisy patch in clean images
    topleft_ROW = np.maximum(0, patchCenterinImgY - halfMaskHeight)
    topleft_COL = np.maximum(0, patchCenterinImgX - halfMaskWidth)
    bottomright_ROW = np.minimum(IMG_SIZE_Y, patchCenterinImgY + halfMaskHeight)
    bottomright_COL = np.minimum(IMG_SIZE_X, patchCenterinImgX + halfMaskWidth)
    
    # Calculate the boundary of the noisy patch in noisy patch
    topleft_row = np.maximum(0, halfMaskHeight - patchCenterinImgY )
    topleft_col = np.maximum(0, halfMaskWidth - patchCenterinImgX )
    bottomright_row = np.minimum(halfMaskHeight + (IMG_SIZE_Y-patchCenterinImgY), 2*halfMaskHeight)
    bottomright_col = np.minimum(halfMaskWidth + (IMG_SIZE_X-patchCenterinImgX), 2*halfMaskWidth)

    return topleft_ROW, topleft_COL, bottomright_ROW, bottomright_COL, topleft_row, topleft_col, bottomright_row, bottomright_col

def calc_drop_height(drop_img):
    drop_img_f = np.uint8(drop_img)

    inside = np.uint8(drop_img_f >= DROP_INNER_THR*drop_img_f.max())

    img_dist=cv2.distanceTransform(inside,cv2.DIST_L2,5)
    #jic, there is no distances
    if img_dist.max() <= 0:
            return np.zeros_like(drop_img_f)

    #normalize distance to 1
    d = img_dist/np.max(img_dist)
    
    # dome profile: x**2+y**2=r**2 where r=1, where y is height and x = (1-d)
    #resolve 
    return np.sqrt((1.0-(1-d)**2))*inside



class WaterDrop(OcclusionBase):

    OCCLUSION_NAME='waterdrop'


    def __init__(self, occ_factor):
        super().__init__(occ_factor, WaterDrop.OCCLUSION_NAME)

        # some generic initializations
        self._w_row_idx_start = int(IMG_SIZE_Y/GRID_NUMBER_Y)*W_ROW_IDX_1D
        self._w_row_idx_finish = int(IMG_SIZE_Y/GRID_NUMBER_Y)*(W_ROW_IDX_1D+1)
        self._w_col_idx_start = int(IMG_SIZE_X/GRID_NUMBER_X)*W_COL_IDX_1D
        self._w_col_idx_finish = int(IMG_SIZE_X/GRID_NUMBER_X)*(W_COL_IDX_1D+1)
        self._w_row_2didx_start = np.transpose(np.tile(self._w_row_idx_start, (GRID_NUMBER_X,1)))
        self._w_col_2didx_start = np.tile(self._w_col_idx_start, (GRID_NUMBER_Y,1))

        MODULE_DIR = os.path.dirname(__file__)

        #TODO make pnf file more configurable... and save space, no need for 3 msk_*
        self._msk_0 = cv2.imread(MODULE_DIR+'/masks/mskg.png')[:,:,0] # example

        # scalers  tune as appropriate for occ_factor 0.1 0.2 0.3
        self.patch_scaler=0.05+(1.0*self._occ_factor) # 0.15,0.25 0.35


    

    def generate_occluded_image(self, image, bboxs = [], seed = 42):

        canvas_drop_height = np.float32(np.zeros([IMG_SIZE_Y,IMG_SIZE_X]))

        patch_center_row_idx, patch_center_col_idx, patch_scale_x, patch_scale_y, patch_size_orient = randomPatch(self._w_row_2didx_start, 
                                                                                                                  self._w_col_2didx_start,
                                                                                                                  random_seed=seed,
                                                                                                                  patch_scaler=self.patch_scaler)
        
        msk_w = np.int32(patch_scale_x*int(self._msk_0.shape[1]))
        msk_h = np.int32(patch_scale_y*int(self._msk_0.shape[0]))
        
        msk_w_half = np.floor(msk_w*0.5).astype(int)
        msk_h_half = np.floor(msk_h*0.5).astype(int)
        
        topleft_ROW, topleft_COL, bottomright_ROW, bottomright_COL, topleft_row, topleft_col, bottomright_row, bottomright_col = clipPatchWithinImg(msk_w_half, 
                                                                                                                                                    msk_h_half, 
                                                                                                                                                    patch_center_col_idx, 
                                                                                                                                                    patch_center_row_idx)
        for i in W_ROW_IDX_1D:
            for j in W_COL_IDX_1D:
                # each window gets a patch
                # Use 3 layers, each is used as a gain depending of the brightness of the window
                # get mask, rotate and scale and multiply by a gain
                msk_0_inst = np.float32(zoomRot(self._msk_0,patch_scale_x[i,j],patch_scale_y[i,j],patch_size_orient[i,j]))
                
                # patch DROPS LAYER0 in canvas
                topleft_ROW_inst = topleft_ROW[i,j]
                bottomright_ROW_inst = bottomright_ROW[i,j]
                topleft_COL_inst = topleft_COL[i,j]
                bottomright_COL_inst = bottomright_COL[i,j]
        
                topleft_row_inst = topleft_row[i,j]
                bottomright_row_inst = bottomright_row[i,j]
                topleft_col_inst = topleft_col[i,j]
                bottomright_col_inst = bottomright_col[i,j]
        
                local_drop_height = calc_drop_height(msk_0_inst)

        
                canvas_patch = canvas_drop_height[
                                    topleft_ROW_inst:bottomright_ROW_inst, 
                                    topleft_COL_inst:bottomright_COL_inst
                                    ]
                occlusion_patch=local_drop_height[
                                        topleft_row_inst:bottomright_row_inst,
                                        topleft_col_inst:bottomright_col_inst
                                        ]
                
                union_mask =(occlusion_patch>0) & (canvas_patch>0)
        
                canvas_patch[union_mask]=canvas_patch[union_mask]*0.99
                occlusion_patch[union_mask]=occlusion_patch[union_mask]*0.99
        
                canvas_drop_height[topleft_ROW_inst:bottomright_ROW_inst, 
                                topleft_COL_inst:bottomright_COL_inst
                                ] = np.maximum(canvas_patch ,occlusion_patch)
                            

        
            # nomalized 0-1.0
        canvas_drop_height = np.clip(canvas_drop_height,0,1.0)

        # 
        _, thresh_img0 = cv2.threshold(canvas_drop_height, 0.0, 1.0, cv2.THRESH_BINARY)# whole mask

        _, thresh_img1 = cv2.threshold(canvas_drop_height, 0.55, 1.0, cv2.THRESH_BINARY)# above 0.55
        _, thresh_img2 = cv2.threshold(canvas_drop_height, 0.85, 1.0, cv2.THRESH_BINARY)# above 0.75
        #_, thresh_img3 = cv2.threshold(canvas_drop_height, 0.90, 1.0, cv2.THRESH_BINARY)# above 0.90


        # 3 levels gauss, let cv2 calculate the kernel based on sigma
        img_brg_gaus1 = cv2.GaussianBlur(image,(0,0),DROP_SIGMAS[0])
        img_brg_gaus2 = cv2.GaussianBlur(image,(0,0),DROP_SIGMAS[1])
        img_brg_gaus3 = cv2.GaussianBlur(image,(0,0),DROP_SIGMAS[2])

        image_with_drops = np.copy(image)
        image_with_drops[thresh_img0>0]=img_brg_gaus1[thresh_img0>0]
        image_with_drops[thresh_img1>0]=img_brg_gaus2[thresh_img1>0]
        image_with_drops[thresh_img2>0]=img_brg_gaus3[thresh_img2>0]
        # smoothen transisions between sigmas levels where we have droplets
        image_with_drops[thresh_img0>0]=cv2.GaussianBlur(image_with_drops,(0,0),FINAL_SIGMA)[thresh_img0>0]

        # rim should be bit darker
        # from the thresh_img0 get the edges magnitude -> Sobel, 
        # where rim we reduce brightness of image
        gx = cv2.Sobel(thresh_img0,cv2.CV_32F,1,0,ksize=3)
        gy = cv2.Sobel(thresh_img0,cv2.CV_32F,0,1,ksize=3)
        gmag=np.sqrt(gx**2+gy**2)

        rim= cv2.GaussianBlur(gmag/np.max(gmag), (0, 0), 1.5)
        image_with_drops=np.float32(image_with_drops)
        # rim only has edges...can be used as mask. where rim is 0... we dont change the main image
        image_with_drops*=(1-RIM_REDUCTION*rim)[:,:,None]


        #overall smoothen of image with blending. this will smooth the transitions
        #apply some smoothen on the canvas_drop_height to smothen transitions 
        #alpha = cv2.GaussianBlur(canvas_drop_height, (0, 0), 1)*MAX_ALPHA_BLEND
        #image_with_drops = alpha[:, :, None]*image_with_drops + (1.0 - alpha[:, :, None])*image


        #image_with_drops=np.uint8(image_with_drops)

        return np.uint8(np.clip(image_with_drops,0,BIT_DEPTH))