clc; clear; close all;

%% %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% PART 0: DATA PREPARATION & AUTO-GENERATION
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
rng(1);

t_vec = (0:0.1:10)'; 
nT = length(t_vec);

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

d3 = exp(0.06*t_vec).*randn(nT, 18)*0.1;
writematrix([t_vec, d3], 'CSV3_varying_M.csv');

M_vals = 1:20; trials = 30;
N = length(M_vals)*trials;

m_list=zeros(N,1); cap_list=zeros(N,1);
surv_list=zeros(N,1); rate_list=zeros(N,1);

k=1;
for m=M_vals
    for t=1:trials
        m_list(k)=m;
        cap_list(k)=min(5, round(0.45*m + randn()*0.3 + 1));
        surv_list(k)=3200 - 120*m + randn()*40;
        rate_list(k)=rand()*0.9;
        k=k+1;
    end
end

writematrix([m_list, cap_list, surv_list, rate_list], 'CSV_Summary_Nearest.csv');
writematrix([m_list, max(0,cap_list-0.8), surv_list+200, max(0,rate_list-0.2)], ...
            'CSV_Summary_Center.csv');

%% ================= CENTER ATTACK =================
run_center('CSV1_center_attack.csv');

%% ================= NEAREST ATTACK =================
run_nearest('CSV2_nearest_attack.csv');

%% ================= VARYING M =================
run_varying('CSV3_varying_M.csv');

%% ================= STATISTICS =================
plot_stats(readmatrix('CSV_Summary_Center.csv'),9,'Center Attack');
plot_stats(readmatrix('CSV_Summary_Nearest.csv'),15,'Nearest Attack');

%% ========================================================================
% ========================= FUNCTIONS BELOW ===============================
% ========================================================================

function run_center(file)

data = readmatrix(file);
t = data(:,1);
X = data(:,2:end)';

X1=X(:,1:end-1); X2=X(:,2:end);
[U,S,V]=svd(X1,'econ');
r=min(8,size(U,2));
Ur=U(:,1:r); Sr=S(1:r,1:r); Vr=V(:,1:r);
Atilde=Ur'*X2*Vr/Sr;
[W,D]=eig(Atilde);
Phi=Ur*W; lambda=diag(D);

figure(1); clf; hold on;
th=linspace(0,2*pi,200);
plot(cos(th),sin(th),'k--');
scatter(real(lambda),imag(lambda),60,'r','filled');
axis equal; grid on;
title(['DMD Eigenvalues: ',file]);

figure(2); clf; set(gcf,'Position',[100 100 1200 300]);
snapshot_plot(X,t);

b=Phi\X(:,1);
time_dyn=zeros(r,length(t));
for k=1:length(t)
    time_dyn(:,k)=b.*(lambda.^(k-1));
end
Xrec=real(Phi*time_dyn);

figure(3); clf; hold on;
plot(t,X(1,:),'k','LineWidth',1.5);
plot(t,Xrec(1,:),'-r','LineWidth',2);
grid on;
title(['DMD Reconstruction: ',file]);
legend('Original Data','DMD Reconstruction','Location','best');

end

function run_nearest(file)

data = readmatrix(file);
t = data(:,1);
X = data(:,2:end)';

X1=X(:,1:end-1); X2=X(:,2:end);
[U,S,V]=svd(X1,'econ');
r=min(8,size(U,2));
Ur=U(:,1:r); Sr=S(1:r,1:r); Vr=V(:,1:r);
Atilde=Ur'*X2*Vr/Sr;
[W,D]=eig(Atilde);
Phi=Ur*W; lambda=diag(D);

figure(4); clf; set(gcf,'Position',[100 100 1200 300]);
snapshot_plot(X,t);

figure(5); clf; hold on;
th=linspace(0,2*pi,200);
plot(cos(th),sin(th),'k--');
scatter(real(lambda),imag(lambda),60,'r','filled');
axis equal; grid on;
title(['DMD Eigenvalues: ',file]);

b=Phi\X(:,1);
time_dyn=zeros(r,length(t));
for k=1:length(t)
    time_dyn(:,k)=b.*(lambda.^(k-1));
end
Xrec=real(Phi*time_dyn);

figure(6); clf; hold on;
plot(t,X(1,:),'k','LineWidth',1.5);
plot(t,Xrec(1,:),'-r','LineWidth',2);
grid on;
title(['DMD Reconstruction: ',file]);
legend('Original Data','DMD Reconstruction','Location','best');

end

function run_varying(file)

data = readmatrix(file);
t = data(:,1);
X = data(:,2:end)';

X1=X(:,1:end-1); X2=X(:,2:end);
[U,S,V]=svd(X1,'econ');
r=min(8,size(U,2));
Ur=U(:,1:r); Sr=S(1:r,1:r); Vr=V(:,1:r);
Atilde=Ur'*X2*Vr/Sr;
[~,D]=eig(Atilde);
lambda=diag(D);

figure(7); clf; set(gcf,'Position',[100 100 1200 300]);
snapshot_plot(X,t);

figure(8); clf; hold on;
th=linspace(0,2*pi,200);
plot(cos(th),sin(th),'k--');
scatter(real(lambda),imag(lambda),60,'r','filled');
axis equal; grid on;
title(['DMD Eigenvalues: ',file]);

end

function snapshot_plot(X,t)

st=[1 round(length(t)*0.3) round(length(t)*0.7) length(t)];
num_prey=floor(size(X,1)/4);

for i=1:4
    subplot(1,4,i); hold on;
    idx=st(i);
    pos=reshape(X(:,idx),2,[])';
    if idx<length(t)
        vel=reshape(X(:,idx+1)-X(:,idx),2,[])';
    else
        vel=zeros(size(pos));
    end
    quiver(pos(1:num_prey,1),pos(1:num_prey,2),...
           vel(1:num_prey,1),vel(1:num_prey,2),2,'b');
    scatter(pos(1:num_prey,1),pos(1:num_prey,2),30,'b');
    quiver(pos(num_prey+1:end,1),pos(num_prey+1:end,2),...
           vel(num_prey+1:end,1),vel(num_prey+1:end,2),2,'k','LineWidth',1.5);
    scatter(pos(num_prey+1:end,1),pos(num_prey+1:end,2),50,'k','filled');
    grid on; axis tight;
    title(['t = ',num2str(t(idx)),' s']);
end

end

function plot_stats(data,startID,label)

M=data(:,1); C=data(:,2); T=data(:,3); R=data(:,4);
uM=unique(M); n=length(uM);

avC=zeros(n,1); mmC=zeros(n,1);
sdC=zeros(n,1); ppC=zeros(n,1);
avT=zeros(n,1); avR=zeros(n,1);

for i=1:n
    idx=(M==uM(i));
    avC(i)=mean(C(idx));
    mmC(i)=max(C(idx))-min(C(idx));
    sdC(i)=std(C(idx));
    ppC(i)=mean(C(idx)./uM(i));
    avT(i)=mean(T(idx));
    avR(i)=mean(R(idx));
end

metrics={avC,mmC,sdC,ppC,avT,avR};
names={'Expectation','Max-Min Difference','Standard Deviation',...
       'Captured Per Predator','Average Survival Time',...
       'Average Survival Rate'};

for j=1:6
    figure(startID+j-1); clf; hold on;

    if j<=4
        raw=C;
    elseif j==5
        raw=T;
    else
        raw=R;
    end

    h1=scatter(M,raw,15,[0.75 0.75 0.75],'x');
    h2=plot(uM,metrics{j},'-ob','LineWidth',2,'MarkerFaceColor','b');

    grid on;
    title([names{j},': ',label]);
    legend([h2 h1],{'Average','Individual Data'},'Location','best');
end

end