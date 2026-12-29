%% ===========================================
% RGB Image Inpainting - Stable Anisotropic & TV + DIP Extras
%% ===========================================

clc; clear; close all;

%% Settings
folderName = 'images';
if ~exist(folderName,'dir')
    mkdir(folderName);
end

imgPath = fullfile(folderName,'image.jpg');
if ~isfile(imgPath)
    error('image.jpg not found in images/ folder!');
end

%% STEP 0: Load JPG, convert to PNG, resize for speed
I_jpg = imread(imgPath);
imwrite(I_jpg, fullfile(folderName,'image.png'));
I = im2double(imread(fullfile(folderName,'image.png')));

% Resize large image for MATLAB Web performance
maxHeight = 512;
if size(I,1) > maxHeight
    I = imresize(I, [maxHeight NaN]); % keep aspect ratio
end

%% STEP 0.05: Image Smoothing (Preprocessing)
fprintf('Applying image smoothing...\n');

I_smooth = I;
sigma = 1.2;   % smoothing strength

for c = 1:3
    I_smooth(:,:,c) = imgaussfilt(I(:,:,c), sigma);
end

figure('Name','Image Smoothing','NumberTitle','off');
subplot(1,2,1), imshow(I), title('Original');
subplot(1,2,2), imshow(I_smooth), title('Smoothed');

% Use smoothed image for damage
I = I_smooth;

%% STEP 0.1: Create Random Mask
mask = zeros(size(I,1), size(I,2));
for k = 1:5
    x = randi([1, size(I,2)-50]);
    y = randi([1, size(I,1)-50]);
    w = randi([20, 50]); h = randi([20,50]);
    mask(y:y+h, x:x+w) = 1;
end
mask = mask | (rand(size(I,1), size(I,2)) < 0.05);
mask = logical(mask);
imwrite(mask, fullfile(folderName,'mask.png'));

%% STEP 0.2: Damaged Image
damaged = I;
for c = 1:3
    tmp = damaged(:,:,c);
    tmp(mask) = 0;
    damaged(:,:,c) = tmp;
end
imwrite(I, fullfile(folderName,'original.png'));
imwrite(damaged, fullfile(folderName,'damaged.png'));

figure('Name','Step 0: Damaged Image','NumberTitle','off','Position',[100 100 1200 400]);
subplot(1,3,1), imshow(I), title('Original');
subplot(1,3,2), imshow(mask), title('Random Mask');
subplot(1,3,3), imshow(damaged), title('Damaged');

%% ===========================================
% STEP 1: Isotropic Diffusion (RGB)
%% ===========================================
u1 = damaged; dt = 0.05; iterations = 50; 
fprintf('Step 1: Isotropic Diffusion...\n');
tic
for c = 1:3
    channel = u1(:,:,c);
    for t = 1:iterations
        uxx = [channel(:,2:end) channel(:,end)] - 2*channel + [channel(:,1) channel(:,1:end-1)];
        uyy = [channel(2:end,:); channel(end,:)] - 2*channel + [channel(1,:); channel(1:end-1,:)];
        laplacian = uxx + uyy;
        channel(mask) = channel(mask) + dt * laplacian(mask);
        channel = min(max(channel,0),1); % clamp
    end
    u1(:,:,c) = channel;
end
time1 = toc;
imwrite(u1, fullfile(folderName,'inpainted_isotropic.png'));

%% ===========================================
% STEP 2: Stable Anisotropic Diffusion (RGB)
%% ===========================================
u2 = damaged; dt = 0.1; iterations = 50; k = 0.2;
fprintf('Step 2: Stable Anisotropic Diffusion...\n');
tic
for c = 1:3
    channel = u2(:,:,c);
    for t = 1:iterations
        [ux, uy] = gradient(channel);
        grad_mag = sqrt(ux.^2 + uy.^2);
        c_coef = exp(-(grad_mag/k).^2);

        % Safe divergence
        div = zeros(size(channel));
        div(2:end-1,2:end-1) = ...
            (c_coef(2:end-1,3:end).*ux(2:end-1,3:end) - c_coef(2:end-1,1:end-2).*ux(2:end-1,1:end-2)) + ...
            (c_coef(3:end,2:end-1).*uy(3:end,2:end-1) - c_coef(1:end-2,2:end-1).*uy(1:end-2,2:end-1));

        channel(mask) = channel(mask) + dt * div(mask);
        channel = min(max(channel,0),1); % clamp
    end
    u2(:,:,c) = channel;
end
time2 = toc;
imwrite(u2, fullfile(folderName,'inpainted_anisotropic.png'));

%% ===========================================
% STEP 3: Stable TV Inpainting (RGB)
%% ===========================================
u3 = damaged; dt = 0.02; iterations = 200; epsilon = 1e-4;
fprintf('Step 3: Stable TV Inpainting...\n');
tic
for c = 1:3
    channel = u3(:,:,c);
    channel(mask) = mean(I(~mask));
    for t = 1:iterations
        [ux, uy] = gradient(channel);
        grad_mag = sqrt(ux.^2 + uy.^2 + epsilon^2);

        div = zeros(size(channel));
        div(2:end-1,2:end-1) = ...
            (ux(2:end-1,3:end)./grad_mag(2:end-1,3:end) - ux(2:end-1,1:end-2)./grad_mag(2:end-1,1:end-2)) + ...
            (uy(3:end,2:end-1)./grad_mag(3:end,2:end-1) - uy(1:end-2,2:end-1)./grad_mag(1:end-2,2:end-1));

        channel(mask) = channel(mask) + dt * div(mask);
        channel = min(max(channel,0),1); % clamp
    end
    u3(:,:,c) = channel;
end
time3 = toc;
imwrite(u3, fullfile(folderName,'inpainted_TV_optimized.png'));


%% ===========================================
% EDGE DETECTION COMPARISON (FINAL RESULTS)
%% ===========================================
fprintf('Edge detection comparison...\n');

gray_orig     = rgb2gray(I);
gray_damaged  = rgb2gray(damaged);
gray_iso      = rgb2gray(u1);
gray_aniso    = rgb2gray(u2);
gray_tv       = rgb2gray(u3);

edges_orig    = edge(gray_orig, 'canny');
edges_damaged = edge(gray_damaged, 'canny');
edges_iso     = edge(gray_iso, 'canny');
edges_aniso   = edge(gray_aniso, 'canny');
edges_tv      = edge(gray_tv, 'canny');

figure('Name','Edge Preservation Comparison','NumberTitle','off','Position',[100 100 1600 500]);
t = tiledlayout(1,5,'Padding','compact','TileSpacing','compact');

nexttile, imshow(edges_orig),    title('Original');
nexttile, imshow(edges_damaged), title('Damaged');
nexttile, imshow(edges_iso),     title('Isotropic');
nexttile, imshow(edges_aniso),   title('Anisotropic');
nexttile, imshow(edges_tv),      title('TV Optimized');

%% ===========================================
% Side-by-Side Comparison (Big)
%% ===========================================
figure('Name','Inpainting Steps Comparison','NumberTitle','off','Position',[100 100 1800 600]);
t = tiledlayout(1,5,'Padding','compact','TileSpacing','compact');
nexttile, imshow(I), title('Original');
nexttile, imshow(damaged), title('Damaged');
nexttile, imshow(u1), title('Isotropic');
nexttile, imshow(u2), title('Anisotropic');
nexttile, imshow(u3), title('TV Optimized');

%% ===========================================
% Zoomed Mask Region
%% ===========================================
% Find bounding box of mask
[yInd, xInd] = find(mask);
y1 = max(min(yInd)-5,1); y2 = min(max(yInd)+5, size(I,1));
x1 = max(min(xInd)-5,1); x2 = min(max(xInd)+5, size(I,2));

figure('Name','Zoomed Masked Region','NumberTitle','off','Position',[100 100 1400 400]);
t2 = tiledlayout(1,5,'Padding','compact','TileSpacing','compact');
nexttile, imshow(I(y1:y2,x1:x2,:)), title('Original');
nexttile, imshow(damaged(y1:y2,x1:x2,:)), title('Damaged');
nexttile, imshow(u1(y1:y2,x1:x2,:)), title('Isotropic');
nexttile, imshow(u2(y1:y2,x1:x2,:)), title('Anisotropic');
nexttile, imshow(u3(y1:y2,x1:x2,:)), title('TV Optimized');

%% ===========================================
% PSNR & MSE Metrics
%% ===========================================
mse1 = mean((I(:)-u1(:)).^2); psnr1 = 10*log10(1/mse1);
mse2 = mean((I(:)-u2(:)).^2); psnr2 = 10*log10(1/mse2);
mse3 = mean((I(:)-u3(:)).^2); psnr3 = 10*log10(1/mse3);

fprintf('\n--- Numerical Results ---\n');
fprintf('Step 1: MSE=%.5f, PSNR=%.2f dB, Time=%.2fs\n', mse1, psnr1, time1);
fprintf('Step 2: MSE=%.5f, PSNR=%.2f dB, Time=%.2fs\n', mse2, psnr2, time2);
fprintf('Step 3: MSE=%.5f, PSNR=%.2f dB, Time=%.2fs\n', mse3, psnr3, time3);

%% ===========================================
% SSIM Metric (RGB)
%% ===========================================
ssim1 = 0; ssim2 = 0; ssim3 = 0;
for c = 1:3
    ssim1 = ssim1 + ssim(I(:,:,c), u1(:,:,c));
    ssim2 = ssim2 + ssim(I(:,:,c), u2(:,:,c));
    ssim3 = ssim3 + ssim(I(:,:,c), u3(:,:,c));
end
ssim1 = ssim1/3; ssim2 = ssim2/3; ssim3 = ssim3/3;

fprintf('Step 1: SSIM=%.4f\n', ssim1);
fprintf('Step 2: SSIM=%.4f\n', ssim2);
fprintf('Step 3: SSIM=%.4f\n', ssim3);
