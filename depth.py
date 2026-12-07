from PIL import Image
import depth_pro
from depth_pro.depth_pro import DEFAULT_MONODEPTH_CONFIG_DICT
from dataclasses import dataclass, replace
import numpy as np
import torch
from pathlib import Path
import cv2
import sys
import argparse
import config
import csv
savefilename = "depth_scale_file2"
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seq", default=config.DEFAULT_SEQ, choices=config.SEQUENCES)
    args = parser.parse_args()
    global ROOT, FX, COMMONSCALE, ROOMSCALE
    ROOMSCALE, COMMONSCALE = config.scale_factors(args.seq)
    ROOT = config.seq_dir(args.seq)
    FX = config.intrinsics(args.seq)[0]    
    with open(ROOT / "associations.txt") as f:
        n_lines = sum(1 for _ in f)
    rng = np.random.default_rng()
    #N = rng.choice(np.arange(3, n_lines), size=50, replace=False)
    N = n_lines - 3
    # print("LENGTH OF N ARRAY",len(N))
    # print(N)
    # da2perf = np.zeros(len(N))
    # dproperf = np.zeros(len(N))
    # room = np.zeros(len(N))
    # common = np.zeros(len(N))
    # scalefactors = np.zeros(len(N))
    # dstmin = np.zeros(len(N))
    da2perf = np.zeros(N)
    dproperf = np.zeros(N)
    room = np.zeros(N)
    common = np.zeros(N)
    scalefactors = np.zeros(N)
    dstmin = np.zeros(N)
    rgbfilenames = [""]*N
    model,transform = depth_pro_init()
    damodel = depth_anything_init()
    with open(ROOT / "associations.txt") as file:
        counter = 0
        idx = counter
        for line in file:
            row = line.split()
            if counter> 2 and counter%5 ==0:
                print("FOR ROW ",counter,":",sep='')
                imgdata = row
                #print("depth_timestamp depth_file rgb_timestamp rgb_file pose_timestamp tx ty tz qx qy qz qw   (quaternion is scalar-last)")
                print("RGB FILE:")
                print(imgdata[3])
                rgbfilenames[idx] = imgdata[3]
                print("DEPTH GROUNDTRUTH FILE:")
                print(imgdata[1])
                counter+=1
                #da2 = depth_anything(ROOT / imgdata[3],damodel)
                dp2 = depth_pro_calc(imgdata,model,transform)
                mc = mathcalc(imgdata)
                dproperf[idx], scalefactors[idx], room[idx], common[idx] = compare(mc,dp2,'pro')
                #da2perf[idx],dstmin[idx] = compare(mc,da2,'')
                idx +=1
            else:
                counter +=1
    #da2perf = da2perf[:idx]
    dproperf = dproperf[:idx]
    scalefactors = scalefactors[:idx]
    dstmin = dstmin[:idx]
    common = common[idx]
    #print("DEPTH ANYTHING ABSREL MEAN: ",np.mean(da2perf))
    print("DEPTH PRO ABSREL MEAN",np.mean(dproperf))
    print("SCALE FACTOR MEAN,MAX,MIN,STANDARD DEVIATION: ",np.mean(scalefactors),np.max(scalefactors),np.min(scalefactors),np.std(scalefactors))
    #print("DST MIN:",np.min(dstmin))
    print("ABSREL WHEN COMPUTED ROOM BY ROOM:", np.mean(room))
    print("ABSREL MEAN WHEN COMPUTED FROM AVERAGE:",np.mean(common))
    headers = ['Filename','Scalefactor']
    with open(savefilename, mode="w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        
        # Write all rows at once
        writer.writerow(headers)
        for i in range(len(scalefactors)):
            row = [rgbfilenames[i], scalefactors[i]]
            writer.writerow(row)
        

def depth_anything_init():
    sys.path.insert(0, str(config.MODELS_ROOT / "Depth-Anything-V2"))
    from depth_anything_v2.dpt import DepthAnythingV2
    DEVICE = 'cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu'

    model_configs = {
        'vits': {'encoder': 'vits', 'features': 64, 'out_channels': [48, 96, 192, 384]},
        'vitb': {'encoder': 'vitb', 'features': 128, 'out_channels': [96, 192, 384, 768]},
        'vitl': {'encoder': 'vitl', 'features': 256, 'out_channels': [256, 512, 1024, 1024]},
        'vitg': {'encoder': 'vitg', 'features': 384, 'out_channels': [1536, 1536, 1536, 1536]}
    }

    encoder = 'vits' # or 'vits', 'vitb', 'vitg'

    model = DepthAnythingV2(**model_configs[encoder])
    model.load_state_dict(torch.load(config.MODELS_ROOT / 'Depth-Anything-V2' / 'checkpoints' / f'depth_anything_v2_{encoder}.pth', map_location='cpu'))
    model = model.to(DEVICE).eval()
    return model
# Load and preprocess an image
def load_bgr(rgb_path):
    """Read an image from disk as a BGR uint8 array (what DA V2's infer_image expects)."""
    img = cv2.imread(str(rgb_path))
    if img is None:
        raise FileNotFoundError(rgb_path)
    return img

def depth_anything(model, image):
    """image: BGR array from load_bgr. Returns the HxW relative inverse depth as numpy."""
    return model.infer_image(image)
# Load and preprocess an image.
def mathcalc(imgdata):
    depthimg = Image.open(ROOT / imgdata[1])
    depth_arr = np.array(depthimg)/config.DEPTH_SCALE
    return depth_arr
def depth_pro_init():
    dp_config = DEFAULT_MONODEPTH_CONFIG_DICT
    new_config = replace(dp_config, checkpoint_uri=str(config.MODELS_ROOT / "ml-depth-pro" / "checkpoints" / "depth_pro.pt"))
    # Load model and preprocessing transform
    model, transform = depth_pro.create_model_and_transforms(new_config,torch.device("cuda:0"))
    model.eval()
    print(next(model.parameters()).device)
    return model, transform
def depth_pro_calc(imgdata,model,transform):
    image_path = ROOT / imgdata[3]
    image, _, f_px = depth_pro.load_rgb(image_path)
    image = transform(image)

    # Run inference.
    prediction = model.infer(image, torch.tensor(FX, device='cuda:0'))
    depth = prediction["depth"]  # Depth in [m].

    focallength_px = prediction["focallength_px"]  # Focal length in pixels.
    print("THEIR FOCAL LENGTH:",focallength_px)
    print("F_PX:",f_px)
    depth_np_pro = depth.detach().cpu().numpy().squeeze()
    return depth_np_pro
def compare(depth_arr,depth_other,str):
    mask = depth_arr>0
    depth_other = depth_other[mask]
    depth_arr = depth_arr[mask]
    print("OUR MAX, MIN, MEDIAN: ",np.max(depth_arr),np.min(depth_arr),np.median(depth_arr))
    print("THEIR MAX, MIN, MEDIAN:",np.max(depth_other),np.min(depth_other),np.median(depth_other))

    diff = depth_arr - depth_other
    print("DIFFERENCE MAX, MIN, MEAN:",np.max(diff),np.min(diff),np.mean(diff))
    if str == 'pro':
        print("OUR FOCAL LENGTH:", FX)
        print("ABSREL: ", np.mean(abs(depth_arr - depth_other)/depth_arr))
        print("delta<1.25", np.sum(np.maximum(abs(depth_arr/depth_other), abs(depth_other/depth_arr)) < 1.25)/np.sum(mask))
        print("ABSREL: CHECK", np.mean(abs(depth_arr - depth_arr)/depth_arr))
        print("delta<1.25: CHECK", np.sum(np.maximum(abs(depth_arr/depth_arr), abs(depth_arr/depth_arr)) < 1.25)/np.sum(mask))
        scale = (np.median(depth_arr)/np.median(depth_other))
        frame = np.mean(abs(depth_arr - (depth_other*(scale)))/(depth_arr))
        print("FRAME BY FRAME SCALE ALIGNED ABSREL: ", frame)
        room = np.mean(abs(depth_arr - (depth_other*(ROOMSCALE)))/(depth_arr))
        print("ROOM BY ROOM SCALE ALIGNED ABSREL: ",room)
        common = np.mean(abs(depth_arr - (depth_other*(COMMONSCALE)))/(depth_arr))
        print("CALIBRATE ONCE SCALE ALIGNED ABSREL: ",common)
        return frame, scale, room, common
    else:
        print("ABSREL: ", np.mean(abs(depth_arr - depth_other)/depth_arr))
        print("delta<1.25", np.sum(np.maximum(abs(depth_arr/depth_other), abs(depth_other/depth_arr)) < 1.25)/np.sum(mask))
        print("ABSREL: CHECK", np.mean(abs(depth_arr - depth_arr)/depth_arr))
        print("delta<1.25: CHECK", np.sum(np.maximum(abs(depth_arr/depth_arr), abs(depth_arr/depth_arr)) < 1.25)/np.sum(mask))
        s,t = stcalc(depth_arr,depth_other)
        absrel = np.mean(abs( (depth_arr) - 1/(depth_other*s + t) )/(depth_arr))
        ds_tmin = np.min(depth_other*s + t)
        print("SCALE ALIGNED ABSREL: ", absrel)
        return absrel, ds_tmin
def stcalc(depth_arr,dat2):
    mask = depth_arr >0
    depth_arr = depth_arr[mask]
    depth_arr = 1/depth_arr
    depth_arr = depth_arr.flatten()
    dat2 = dat2[mask]
    dat2 = dat2.flatten()
    A = np.column_stack([dat2, np.ones_like(dat2)]) # Shape: (2500, 2)

    # 3. Solve 
    coefficients, residuals, rank, s = np.linalg.lstsq(A, depth_arr, rcond=None)
    slope, intercept = coefficients

    print(f"Fitted Global Relationship: y = {slope:.4f}x + {intercept:.4f}")
    return slope, intercept
if __name__ == "__main__":
    main()