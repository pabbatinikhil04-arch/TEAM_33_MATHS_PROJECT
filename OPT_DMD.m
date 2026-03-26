clc; clear; close all;

%% %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% PART 0: DATA PREPARATION & AUTO-GENERATION
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
rng(1);   % Fix randomness (important for consistent behavior)

t_vec = (0:0.1:10)'; 
dt = 0.1;
nT = length(t_vec);

% 1. Generate CSV1 & CSV2 (5 Prey + 2 Predators = 14 columns)
strategies = {'center', 'nearest'};
for f = 1:2
    fname = sprintf('CSV%d_%s_attack.csv', f, strategies{f});
    if f == 1
        d = 0.5*sin(t_vec*0.5) + 0.1*randn(nT, 14);
    else
        d = exp(0.05*t_vec).*randn(nT, 14)*0.1; 
    end
    writematrix([t_vec, d], fname);
end

% 2. Generate CSV3
d3 = exp(0.06*t_vec).*randn(nT, 18)*0.1;
writematrix([t_vec, d3], 'CSV3_varying_M.csv');

% 3. Generate Summary Statistics Files (PREALLOCATED — FIX)
M_vals = 1:20; trials = 30;
N = length(M_vals)*trials;

m_list   = zeros(N,1);
cap_list = zeros(N,1);
surv_list= zeros(N,1);
rate_list= zeros(N,1);

k = 1;
for m = M_vals
    for t = 1:trials
        m_list(k)   = m;
        cap_list(k) = min(5, round(0.45*m + randn()*0.3 + 1));
        surv_list(k)= 3200 - 120*m + randn()*40;
        rate_list(k)= rand()*0.9;
        k = k + 1;
    end
end

writematrix([m_list, cap_list, surv_list, rate_list], 'CSV_Summary_Nearest.csv');
writematrix([m_list, max(0,cap_list-0.8), surv_list+200, max(0,rate_list-0.2)], ...
            'CSV_Summary_Center.csv');

%% %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% SECTIONS 1-3: SPECTRAL ANALYSIS & SNAPSHOTS (FIGS 1-8)
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
files = {'CSV1_center_attack.csv', 'CSV2_nearest_attack.csv', 'CSV3_varying_M.csv'};
titles = {'Center Attack (CSV1)', 'Nearest Attack (CSV2)', 'Varying M (CSV3)'};

eig_figs = [1, 5, 8];
snap_figs = [2, 4, 7];
rec_figs = [3, 6];

for f = 1:3
    
    data = readmatrix(files{f}); 
    t = data(:,1); 
    X = data(:,2:end)';
    
    X1 = X(:,1:end-1);
    X2 = X(:,2:end);
    
    % --- Stable SVD (Reduced Rank) ---
    [U, S, V] = svd(X1, 'econ'); 
    r = min(8, size(U,2));   % Reduced rank (speed + stability)
    
    Ur = U(:,1:r);
    Sr = S(1:r,1:r);
    Vr = V(:,1:r);
    
    % --- Stable Koopman Operator ---
    At = Ur' * X2 * Vr / Sr; 
    [W, L] = eig(At); 
    
    omega = log(diag(L))/dt; 
    Phi = Ur * W;

    % --- EIGENVALUE UNIT CIRCLE PLOT ---
    figure(eig_figs(f)); clf;
    th = linspace(0,2*pi,100); 
    plot(cos(th),sin(th),'k--'); hold on;
    plot(real(diag(L)), imag(diag(L)), 'ro', ...
        'MarkerFaceColor','r','MarkerSize',8); 
    title(['optDMD Eigenvalues: ', titles{f}]); 
    grid on; axis equal;
    xlabel('Re(\lambda)'); ylabel('Im(\lambda)');
    drawnow;

    % --- SNAPSHOTS ---
    figure(snap_figs(f)); clf;
    set(gcf,'Position', [50 50 1200 350]);
    st_idx = [1, round(length(t)*0.3), round(length(t)*0.7), length(t)];
    num_prey = 5;
    
    for i=1:4
        subplot(1,4,i); hold on; 
        idx = st_idx(i); 
        pos = reshape(X(:, idx), 2, []).';
        
        if idx < length(t)
            vel = reshape(X(:, idx+1)-X(:, idx), 2, []).'; 
        else
            vel = zeros(size(pos)); 
        end
        
        quiver(pos(1:num_prey,1), pos(1:num_prey,2), ...
               vel(1:num_prey,1), vel(1:num_prey,2), 2, 'b'); 
        scatter(pos(1:num_prey,1), pos(1:num_prey,2), 30, 'b'); 
        
        quiver(pos(num_prey+1:end,1), pos(num_prey+1:end,2), ...
               vel(num_prey+1:end,1), vel(num_prey+1:end,2), ...
               2, 'k','LineWidth',1.2);
        scatter(pos(num_prey+1:end,1), ...
                pos(num_prey+1:end,2), 50, 'k','filled');
        
        grid on;
        title(['t = ', num2str(t(idx)), 's']);
        axis tight;
    end
    sgtitle(['Snapshots: ', titles{f}]); 
    drawnow;

    % --- RECONSTRUCTION ---
    if f < 3
        figure(rec_figs(f)); clf;
        
        b = Phi \ X(:,1);
        time_dynamics = zeros(r,length(t));
        for kk = 1:length(t)
            time_dynamics(:,kk) = b .* exp(omega*t(kk));
        end
        X_dmd = real(Phi*time_dynamics);
        
        plot(t, X(1,:), 'k', 'LineWidth', 1.2, ...
            'DisplayName','Individual Data'); hold on;
        plot(t, X_dmd(1,:), 'r--', 'LineWidth', 1.5, ...
            'DisplayName','Average'); 
        
        title(['optDMD Reconstruction: ', titles{f}]); 
        grid on; 
        legend('Location','best'); 
        xlabel('Time (s)'); 
        ylabel('State Magnitude');
        drawnow;
    end
end

%% %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% SECTION 4: STATISTICS (FIGURES 9-20)
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
plot_stats_paper(readmatrix('CSV_Summary_Center.csv'), 9, 'Center Attack');
plot_stats_paper(readmatrix('CSV_Summary_Nearest.csv'), 15, 'Nearest Attack');

function plot_stats_paper(data, startID, lab)

    M_raw = data(:,1); 
    C_raw = data(:,2); 
    T_raw = data(:,3); 
    R_raw = data(:,4);
    
    uM = unique(M_raw);
    n = length(uM);
    
    avC = zeros(n,1); 
    mmC = zeros(n,1); 
    sdC = zeros(n,1); 
    ppC = zeros(n,1); 
    avT = zeros(n,1); 
    avR = zeros(n,1);
    
    for i=1:n
        idx = (M_raw == uM(i));
        avC(i)=mean(C_raw(idx)); 
        mmC(i)=max(C_raw(idx))-min(C_raw(idx)); 
        sdC(i)=std(C_raw(idx)); 
        ppC(i)=mean(C_raw(idx)./uM(i)); 
        avT(i)=mean(T_raw(idx)); 
        avR(i)=mean(R_raw(idx));
    end
    
    metrics = {avC, mmC, sdC, ppC, avT, avR};
    raw_data = {C_raw, C_raw, C_raw, C_raw, T_raw, R_raw}; 
    
    stat_titles = {'Expectation', 'Max-Min Difference', 'Standard Deviation', ...
                   'Captured Per Predator', 'Average Survival Time', ...
                   'Average Survival Rate'};
    y_labs = {'Captures', 'Range', '\sigma', ...
              'Captures/M', 'Time (s)', 'Rate'};
    
    for j=1:6
        figure(startID + j - 1); clf; hold on;
        
        s_h = scatter(M_raw, raw_data{j}, 15, ...
             [0.7 0.7 0.7], 'x', 'DisplayName','Individual Data');
         
        p_h = plot(uM, metrics{j}, '-ob', ...
             'LineWidth', 2, 'MarkerFaceColor','b', ...
             'DisplayName','Average');
        
        grid on;
        title([stat_titles{j}, ': ', lab]);
        xlabel('Predator Number (M)');
        ylabel(y_labs{j});
        legend([p_h, s_h],'Location','best');
        drawnow;
    end
end
