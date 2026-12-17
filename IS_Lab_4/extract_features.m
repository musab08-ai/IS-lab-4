function features = extract_features(file_name, num_rows)
% features = extract_features(file_name, num_rows)
% Example: features = extract_features('train_data.png', 8);
% Returns a cell array with one 35x1 feature vector (values 0..1) per symbol,
% in reading order (row by row, left to right).

%% Read the image
img = imread(file_name);
if size(img,3) > 3, img = img(:,:,1:3); end            % drop alpha channel
if size(img,3) == 1, img = repmat(img,[1 1 3]); end    % grayscale -> RGB
figure(12), imshow(img)

%% Segmentation of the symbols
gray = rgb2gray(img);
threshold = graythresh(gray);
bw = imbinarize(gray, threshold);                      % binary image
figure(1), imshow(bw)
edges = edge(uint8(bw));                               % object contours
figure(2), imshow(edges)
dilated = imdilate(edges, strel('square',7));          % close the contours
figure(3), imshow(dilated)
filled = imfill(dilated,'holes');                      % fill the objects
figure(4), imshow(filled)
[labeled, num_objects] = bwlabel(filled);              % number the objects
if mod(num_objects, num_rows) ~= 0
    error(['Found %d objects, which is not divisible by %d rows. ' ...
           'Check the image: extra marks or touching symbols.'], num_objects, num_rows);
end

props = regionprops(labeled);
boxes = reshape([props.BoundingBox], [4 num_objects]);
centers = reshape([props.Centroid], [2 num_objects])';
centers(:,3) = 1:num_objects;                          % object number
centers = sortrows(centers, 2);                        % sort by y (rows)
symbols_per_row = num_objects/num_rows;
for k = 1:num_rows                                     % sort by x inside each row
    r = (k-1)*symbols_per_row+1 : k*symbols_per_row;
    centers(r,:) = sortrows(centers(r,:), 3);
end

% cut every symbol out of the binary image
objects = cell(1,num_objects);
for k = 1:num_objects
    objects{k} = imcrop(bw, boxes(:, centers(k,3)));
end
figure(5)
for k = 1:num_objects
    subplot(num_rows, symbols_per_row, k), imshow(objects{k})
end

% remove white margins around each symbol
for k = 1:num_objects
    segment = objects{k};
    [height, width] = size(segment);
    segment(:, sum(segment,1) == height) = [];         % white columns
    [height, width] = size(segment);
    segment(sum(segment,2) == width, :) = [];          % white rows
    objects{k} = segment;
end
figure(6)
for k = 1:num_objects
    subplot(num_rows, symbols_per_row, k), imshow(objects{k})
end

%% Resize each symbol to 70x50 and compute 35 features (7x5 blocks of 10x10)
features = cell(1,num_objects);
for k = 1:num_objects
    resized = imresize(objects{k}, [70 50]);
    block_values = zeros(1,35);
    for m = 1:7
        for n = 1:5
            block = resized(m*10-9:m*10, n*10-9:n*10);
            block_values((m-1)*5+n) = sum(block(:));
        end
    end
    block_values = (100 - block_values)/100;           % normalise to [0,1]
    features{k} = block_values(:);
end
end
