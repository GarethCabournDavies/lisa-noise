from lisa_noise.io.read import read_mojito_data, process_mojito_data

# Read in the data stream
data_file = "../mojito_data/noise_data/NOISE_731d_0.25s_L1_source0_0_20251206T220508924302Z.h5"
data = read_mojito_data(data_file)

# Process the data
processed_data = process_mojito_data(data)
print(f"Available TDI channels: {list(data['tdis'].keys())}")





