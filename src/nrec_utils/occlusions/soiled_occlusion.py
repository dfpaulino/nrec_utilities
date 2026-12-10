import numpy as np
import cv2
import os
from nrec_utils.occlusions.occlusion_base import OcclusionBase

BIT_DEPTH = 255
IMG_SIZE_Y = 480
IMG_SIZE_X = 720
GRID_NUMBER_Y = 10
GRID_NUMBER_X = 10

W_ROW_IDX_1D = np.arange(0,GRID_NUMBER_Y,1,dtype=int)
W_COL_IDX_1D = np.arange(0,GRID_NUMBER_X,1,dtype=int)

#Gain for bright area
DROPS_TRANS0 = 0.25 #0.75
#Gain for mid-bright area
DROPS_TRANS1 = 0.125 #0.125
#Gain for dark area
DROPS_TRANS2 = 0.75 #0.75

DROPS_SIZESPREAD_MEAN_NOE = 8
DROPS_AVG_SIZE_SCALER =0.7 # default vaule. controled by self_drop_scaler

BLUR_LAYER_ON = 1
BLUR_KSCALE = 0.01
BLUR_KROTA = 30

# flag to activate obstruction
OPAQUE_OBSTRUCTION = 1
OPACITY = 0.7 # not used

SOIL_DARK = np.array([30,48,70],dtype=np.uint8) # wet soil BRG
SOIL_LIGHT = np.array([85,118,150],dtype=np.uint8) # wet soil BRG
SOIL_GAIN=4
MAX_ALPHA_SOIL = 0.99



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

def weightImginGrids(img,
                     w_row_idx_start, w_row_idx_finish, 
                     w_col_idx_start, w_col_idx_finish, 
                      w_0, w_1, w_2,opacity=OPACITY ):
    """
    Split the image into a GRID_NUMBER_Y x GRID_NUMBER_X grid and sort each
    cell into one of 3 brightness levels.

    The brightness of a cell is the sum of its pixel values. It is compared
    against th, the maximum possible brightness of a cell (all pixels at 255):
        bright:     sum >= 3/4 * th
        mid-bright: 3/8 * th <= sum < 3/4 * th
        dark:       sum < 3/8 * th
    Each cell's sum goes into the output for its level. The other two
    outputs are 0 for that cell.
    If OPAQUE_OBSTRUCTION is on, th/3 is subtracted from every cell of all
    three outputs and the result is multiplied by opacity.

    Input
        img: np.ndarray (IMG_SIZE_Y, IMG_SIZE_X), single channel image
        w_row_idx_start, w_row_idx_finish: start/end row index of each grid row
        w_col_idx_start, w_col_idx_finish: start/end col index of each grid col
        w_0, w_1, w_2: zero arrays (GRID_NUMBER_Y, GRID_NUMBER_X) to fill
            (they are modified in place)
        opacity: scale factor used when OPAQUE_OBSTRUCTION is on

    Output
        w_0: brightness of the bright cells
        w_1: brightness of the mid-bright cells
        w_2: brightness of the dark cells
    """

    # reset grid
    w = np.int64(np.zeros([GRID_NUMBER_Y,GRID_NUMBER_X]))

    for i in W_ROW_IDX_1D:
        for j in W_COL_IDX_1D:
            w[i,j] = np.sum(img[w_row_idx_start[i]:w_row_idx_finish[i],w_col_idx_start[j]:w_col_idx_finish[j]])
    
    # th larget brightness in a cell
    th = int(IMG_SIZE_Y/GRID_NUMBER_Y*IMG_SIZE_X/GRID_NUMBER_X*BIT_DEPTH) # assuming a grid of 255
    th0 = int(th*3/4)
    th1 = int(th0/2)

    # 3 levels of brigntess
    w_0[w>=th0] = w[w>=th0]
    w_0 = np.int32(w_0)
    w_1[w>=th1] = w[w>=th1]
    w_1[w>=th0] = 0
    w_1 = np.int32(w_1)
    w_2[w<th1] = w[w<th1]
    w_2 = np.int32(w_2)

    if OPAQUE_OBSTRUCTION == 1:
        # subtract 1/3 of brightness
        w_0 = (w_0 - th/3)*opacity
        w_1 = (w_1 - th/3)*opacity
        w_2 = (w_2 - th/3)*opacity
        #w_0 = np.where(w_0!=0,(w_0 - th/3)*OPACITY,0)
        #w_1 = np.where(w_1!=0,(w_1 - th/3)*OPACITY,0)
        #w_2 = np.where(w_2!=0,(w_2 - th/3)*OPACITY,0)

    return w_0, w_1, w_2

def randomPatch(w_row_2didx_start,w_col_2didx_start,patch_scaler=DROPS_AVG_SIZE_SCALER):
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
    # 1 patch per grid
    # get random patch position relative to a grid shape
    patch_center_row_relatidx = np.int32(np.random.rand(GRID_NUMBER_Y, GRID_NUMBER_X)*IMG_SIZE_Y/GRID_NUMBER_Y)
    patch_center_col_relatidx = np.int32(np.random.rand(GRID_NUMBER_Y, GRID_NUMBER_X)*IMG_SIZE_X/GRID_NUMBER_X)
    patch_center_row_idx = patch_center_row_relatidx + w_row_2didx_start
    patch_center_col_idx = patch_center_col_relatidx + w_col_2didx_start

    # get random patch size and shape
    patch_size_shape = np.random.poisson(lam = DROPS_SIZESPREAD_MEAN_NOE, size = (GRID_NUMBER_Y,GRID_NUMBER_X,2))/DROPS_SIZESPREAD_MEAN_NOE*patch_scaler
    patch_size_orient = np.int32(np.random.rand(GRID_NUMBER_Y, GRID_NUMBER_X)*360)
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

def soil_texture(img_w,img_h,cells=(6,12,24),cell_weight=(0.5,0.3,0.2)):
    """
    generates gradient matrix of shape img_h and img_w.
    The values can be used to generate random patterns similar to perlin noise.
    In this case its used to generate patterns of soil.

    Texture is generated by adding layers of random values
    Input
        img_h: image height
        img_w: image witdh
        cells: tuple of cells. more cells gives finer detail
        weights: weight per cell. weight to apply to each value for the cell
    """
    texture = np.zeros((img_h,img_w),dtype=np.float32)

    img_aspect_ratio = img_h/img_w
    for cell,weight in zip(cells,cell_weight):
        # create a random matrix with shape with same aspect ratio as image
        aux = np.random.rand(max(2,int(cell*img_aspect_ratio)),cell).astype(np.float32)
        texture+=weight*cv2.resize(aux,(img_w,img_h),interpolation=cv2.INTER_CUBIC)

    # between -3sigma and +3 sigma
    lo,hi = np.percentile(texture,(0.135,99.865))
    #normalize and clip
    texture_n = (texture - lo)/(hi - lo) 
    return np.clip(texture_n,0,1)

class SoiledLens(OcclusionBase):

    OCCLUSION_NAME='soil'


    def __init__(self, occ_factor):
        super().__init__(occ_factor, SoiledLens.OCCLUSION_NAME)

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
        self._msk_1 = cv2.imread(MODULE_DIR+'/masks/mskg.png')[:,:,0] # example
        self._msk_2 = cv2.imread(MODULE_DIR+'/masks/mskg.png')[:,:,0] # example

        # scalers  tune as appropriate for occ 0.1 0.2 0.3
        self.patch_scaler=0.05+(1.0*self._occ_factor) # 0.1,0.2 0.3
        self.opacity=0.5+self._occ_factor# 0.6  0.7  0.8

    

    def generate_occluded_image(self, image, bboxs = [], seed = 42):

        dstImg = np.uint8(np.zeros([IMG_SIZE_Y,IMG_SIZE_X,3]))
        obs_canvas_output = np.int32(np.zeros([IMG_SIZE_Y,IMG_SIZE_X]))
        obs_canvas = np.int32(np.zeros([IMG_SIZE_Y,IMG_SIZE_X]))
        obs_dst_img = np.uint8(np.zeros([IMG_SIZE_Y,IMG_SIZE_X,3]))

        gray_image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

        # get 3 brightness grids (10 by 10) used as Gains
        w_0 = np.zeros([GRID_NUMBER_Y,GRID_NUMBER_X])
        w_1 = np.zeros([GRID_NUMBER_Y,GRID_NUMBER_X])
        w_2 = np.zeros([GRID_NUMBER_Y,GRID_NUMBER_X])

        w_0, w_1, w_2 = weightImginGrids(gray_image,
                                            self._w_row_idx_start, self._w_row_idx_finish, 
                                            self._w_col_idx_start, self._w_col_idx_finish,
                                            w_0, w_1, w_2,
                                            opacity=self.opacity  )
        
        patch_center_row_idx, patch_center_col_idx, patch_scale_x, patch_scale_y, patch_size_orient = randomPatch(self._w_row_2didx_start, 
                                                                                                                  self._w_col_2didx_start,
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
                msk_0_inst = np.float32(zoomRot(self._msk_0,patch_scale_x[i,j],patch_scale_y[i,j],patch_size_orient[i,j])*DROPS_TRANS0)
                # normalize mask (10,10) at window i,j, and multiply that mask by the normalized value for window
                msk_0_inst = np.int32(w_0[i,j]/(int(IMG_SIZE_Y/GRID_NUMBER_Y)*int(IMG_SIZE_X/GRID_NUMBER_X)*BIT_DEPTH)*msk_0_inst)
                
                # patch DROPS LAYER0 in canvas
                topleft_ROW_inst = topleft_ROW[i,j]
                bottomright_ROW_inst = bottomright_ROW[i,j]
                topleft_COL_inst = topleft_COL[i,j]
                bottomright_COL_inst = bottomright_COL[i,j]
        
                topleft_row_inst = topleft_row[i,j]
                bottomright_row_inst = bottomright_row[i,j]
                topleft_col_inst = topleft_col[i,j]
                bottomright_col_inst = bottomright_col[i,j]
        
                obs_canvas[topleft_ROW_inst:bottomright_ROW_inst, 
                            topleft_COL_inst:bottomright_COL_inst
                            ] = obs_canvas[
                                        topleft_ROW_inst:bottomright_ROW_inst, 
                                        topleft_COL_inst:bottomright_COL_inst
                                        ] + msk_0_inst[
                                            topleft_row_inst:bottomright_row_inst,
                                            topleft_col_inst:bottomright_col_inst
                                            ]
        
                msk_1_inst = np.float32(zoomRot(self._msk_1,patch_scale_x[i,j],patch_scale_y[i,j],patch_size_orient[i,j])*DROPS_TRANS1)
                msk_1_inst = np.int32(w_1[i,j]/(int(IMG_SIZE_Y/GRID_NUMBER_Y)*int(IMG_SIZE_X/GRID_NUMBER_X)*BIT_DEPTH)*msk_1_inst)
                   
                # patch DROPS LAYER1 in canvas
                obs_canvas[topleft_ROW_inst:bottomright_ROW_inst, 
                            topleft_COL_inst:bottomright_COL_inst
                            ] = obs_canvas[
                                        topleft_ROW_inst:bottomright_ROW_inst, 
                                        topleft_COL_inst:bottomright_COL_inst
                                        ] + msk_1_inst[
                                            topleft_row_inst:bottomright_row_inst,
                                            topleft_col_inst:bottomright_col_inst
                                            ]
                msk_2_inst = np.float32(zoomRot(self._msk_2,patch_scale_x[i,j],patch_scale_y[i,j],patch_size_orient[i,j])*DROPS_TRANS2)
                msk_2_inst = np.int32(w_2[i,j]/(int(IMG_SIZE_Y/GRID_NUMBER_Y)*int(IMG_SIZE_X/GRID_NUMBER_X)*BIT_DEPTH)*msk_2_inst)
                    
                # patch DROPS LAYER2 in canvas
                obs_canvas[topleft_ROW_inst:bottomright_ROW_inst, 
                            topleft_COL_inst:bottomright_COL_inst
                            ] = obs_canvas[
                                        topleft_ROW_inst:bottomright_ROW_inst, 
                                        topleft_COL_inst:bottomright_COL_inst
                                        ] + msk_2_inst[
                                            topleft_row_inst:bottomright_row_inst,
                                            topleft_col_inst:bottomright_col_inst
                                            ]

        
        obs_canvas_output = np.int32(np.clip(obs_canvas, (-1)*BIT_DEPTH, BIT_DEPTH))
        # we can use the obd_canvas as a gain factor if we normalize
        # obs_canvas has negative values with max of 0         
        alpha = np.clip(-obs_canvas,0,BIT_DEPTH)/BIT_DEPTH
        alpha = np.clip(SOIL_GAIN*alpha,0,MAX_ALPHA_SOIL)[:,:,np.newaxis]

        tex = soil_texture(IMG_SIZE_X,IMG_SIZE_Y)
        soil = tex[:,:,np.newaxis]*SOIL_DARK 

        obs_dst_img = alpha*soil + (1 - alpha)*image
        #obs_dst_img[:,:,0] = np.uint8(np.clip(obs_canvas_output+np.int32(image[:,:,0]),0,BIT_DEPTH))
        #obs_dst_img[:,:,1] = np.uint8(np.clip(obs_canvas_output+np.int32(image[:,:,1]),0,BIT_DEPTH))
        #obs_dst_img[:,:,2] = np.uint8(np.clip(obs_canvas_output+np.int32(image[:,:,2]),0,BIT_DEPTH))
        #covered_area =np.sum(-obs_canvas>0)/(alpha.shape[0]*alpha.shape[1])
        #print (f'covered area for occ_factor {self._occ_factor} = {covered_area}')

        return np.uint8(np.clip(obs_dst_img,0,BIT_DEPTH))