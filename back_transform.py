import numpy as np
from PIL import Image
from pathlib import Path
import open3d as o3d
from scipy.spatial.transform import Rotation as R
import time
def main():
    N = 11
    # 2. Create an empty Open3D PointCloud object
    pcd = o3d.geometry.PointCloud()
    with open("associations.txt") as file:
        counter = 0
        start_time = time.perf_counter()
        for line in file:
            row = line.split()
            if counter < 3:
                counter += 1
            elif counter == 3:
                imgdata = row
                color, pos = backprop(imgdata)
                counter +=1
            elif counter% N == 0 and row != [] and counter >3:
                img_data = row
                counter += 1
                color1,pos1 = backprop(img_data)
                color = np.concatenate((color,color1),axis=0)
                pos = np.concatenate((pos,pos1),axis=0)
            else:
                counter +=1

    #3. Assign the NumPy coordinates to the point cloud
    end_time = time.perf_counter()
    time_elapsed = end_time - start_time
    pcd.points = o3d.utility.Vector3dVector(pos)
    # Optional: Add colors (RGB values normalized between 0 and 1)
    pcd.colors = o3d.utility.Vector3dVector(color[:,:3])

    # Define voxel size (the larger the size, the more aggressive the downsampling)
    voxel_size = 0.0125

    # Apply voxel downsampling
    downsampled_pcd = pcd.voxel_down_sample(voxel_size=voxel_size)
    print(f"Task completed in {time_elapsed:.6f} seconds")
    print(f"Original points: {len(pcd.points)} -> Downsampled points: {len(downsampled_pcd.points)}")


    # 4. Visualize the result
    o3d.visualization.draw_geometries([downsampled_pcd])
    # Save the point cloud to a file (.ply, .pcd, or .xyz)
    success = o3d.io.write_point_cloud(
        filename="freiburg1_xyz_1.ply",
        pointcloud=pcd,
        write_ascii=False,  # Set to True for human-readable text format
        compressed=False,  # Set to True for compressed format (if supported)
    )

    if success:
        print("Point cloud successfully saved!")
    else:
        print("Failed to save point cloud.")
def backprop(imgdata):
    #print("Initializing data:")
    #print("depth_timestamp depth_file rgb_timestamp rgb_file pose_timestamp tx ty tz qx qy qz qw   (quaternion is scalar-last)")
    #print(imgdata)
    BASE = Path(__file__).resolve().parent
    #print("OPENING RGB IMAGE", imgdata[3])
    img = Image.open(BASE / imgdata[3])
    #print("OPENING DEPTH IMAGE", imgdata[1])
    depthimg = Image.open(BASE / imgdata[1])
    quat = [float(imgdata[8]),float(imgdata[9]),float(imgdata[10]),float(imgdata[11])]
    #print("DEFINING QUATERNION FROM FILE", quat)
    position = [float(imgdata[5]),float(imgdata[6]),float(imgdata[7])]
    #print("DEFINING POSITION FROM FILE", position)
    #camera intrinsics
    cx = 319.5
    cy = 239.5
    fx = 525.0
    fy = 525.0
    rot = R.from_quat(quat)
    arr = np.array(img)
    #print("CREATING ARRAY FROM IMAGE:",imgdata[3])
    #print(arr)
    depth_arr = np.array(depthimg)
    mask = depth_arr>0
    #print("CREATING DEPTH ARRAY FROM IMAGE:",imgdata[1])
    #print(depth_arr)
    height,width,colornum = arr.shape
    #print("SHAPE OF RGB ARRAY CREATED: ", height,width,colornum)
    height1,width1 = depth_arr.shape
    #print("SHAPE OF DEPTH ARRAY CREATED: ", height1,width1)
    #need an array the size of a png image with two values at each point in the array; 
    indices = np.indices((height,width))
    zmat = depth_arr/5000
    x1mat = (zmat*(indices[1] - cx)/fx)
    y1mat = (zmat*(indices[0] - cy)/fy) 
    pts_cam = np.stack([x1mat,y1mat,zmat], axis = -1)[mask]
    pts_world= rot.apply(pts_cam) + position
    backpropcolormat = (arr/255.0)[mask]
    backpropposmat = np.stack(pts_world)
    return backpropcolormat, backpropposmat

    # flip_transform = [[1, 0, 0, 0],
    #                 [0, -1, 0, 0],
    #                 [0, 0, -1, 0],
    #                 [0, 0, 0, 1]]
    # pcd2.transform(flip_transform)




if __name__ == "__main__":
    main()
    

