"""
Sistema Completo de Análise de Dados NDT
Gera todos os dados, tabelas e gráficos necessários para o relatório LaTeX

Estrutura de saída:
- results/
  - tables/          (tabelas em Excel e LaTeX)
  - figures/         (todos os gráficos em alta resolução)
  - data/            (dados processados)
  - summary.txt      (resumo textual dos resultados)
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from scipy.special import beta as beta_func, gamma as gamma_func
import warnings
warnings.filterwarnings('ignore')
import os

# Configurações globais
plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")
FIGSIZE_LARGE = (14, 10)
FIGSIZE_MEDIUM = (12, 8)
FIGSIZE_SMALL = (10, 6)
DPI = 300

class NDTAnalyzer:
    """Classe principal para análise completa dos dados NDT"""
    
    def __init__(self, csv_path):
        self.csv_path = csv_path
        self.df = None
        self.results_dir = 'results'
        self._create_directories()
        
    def _create_directories(self):
        """Cria estrutura de diretórios para os resultados"""
        dirs = ['results/tables', 'results/figures', 'results/data']
        for d in dirs:
            os.makedirs(d, exist_ok=True)
    
    def load_and_preprocess(self):
        """Carrega e processa o dataset"""
        print("Carregando dados...")
        self.df = pd.read_csv(self.csv_path)
        
        # Converter colunas para numérico
        numeric_cols = ['download_throughput_bps', 'upload_throughput_bps',
                       'rtt_download_sec', 'rtt_upload_sec', 'packet_loss_percent']
        
        for col in numeric_cols:
            if col in self.df.columns:
                self.df[col] = pd.to_numeric(self.df[col], errors='coerce')
        
        # Remover valores nulos
        self.df = self.df.dropna(subset=numeric_cols)
        
        # Converter perda de pacotes para fração [0,1]
        if 'packet_loss_percent' in self.df.columns:
            self.df['packet_loss_fraction'] = self.df['packet_loss_percent'] / 100.0
        
        print(f"Dataset carregado: {len(self.df)} linhas, {len(self.df.columns)} colunas")
        return self.df
    
    def compute_descriptive_stats(self):
        """Calcula estatísticas descritivas por cliente e servidor"""
        print("\nCalculando estatísticas descritivas...")
        
        variables = ['download_throughput_bps', 'upload_throughput_bps',
                    'rtt_download_sec', 'rtt_upload_sec', 'packet_loss_fraction']
        
        quantiles = [0.5, 0.9, 0.95, 0.99]
        
        # Estatísticas por cliente
        client_stats = {}
        if 'client' in self.df.columns:
            for client in self.df['client'].unique():
                client_data = self.df[self.df['client'] == client]
                client_stats[client] = self._compute_stats(client_data, variables, quantiles)
        
        # Estatísticas por servidor
        server_stats = {}
        if 'server' in self.df.columns:
            for server in self.df['server'].unique():
                server_data = self.df[self.df['server'] == server]
                server_stats[server] = self._compute_stats(server_data, variables, quantiles)
        
        # Salvar em Excel
        self._save_stats_to_excel(client_stats, 'results/tables/stats_by_client.xlsx')
        self._save_stats_to_excel(server_stats, 'results/tables/stats_by_server.xlsx')
        
        # Salvar tabelas para LaTeX
        self._save_latex_tables(client_stats, server_stats)
        
        return client_stats, server_stats
    
    def _compute_stats(self, data, variables, quantiles):
        """Calcula estatísticas para um subset dos dados"""
        stats_dict = {}
        for var in variables:
            if var in data.columns:
                values = data[var].dropna()
                stats_dict[var] = {
                    'mean': values.mean(),
                    'median': values.median(),
                    'std': values.std(),
                    'var': values.var(),
                    'min': values.min(),
                    'max': values.max(),
                    'count': len(values)
                }
                for q in quantiles:
                    stats_dict[var][f'q{int(q*100)}'] = values.quantile(q)
        return stats_dict
    
    def _save_stats_to_excel(self, stats_dict, filepath):
        """Salva estatísticas em Excel"""
        rows = []
        for entity, vars_dict in stats_dict.items():
            for var, stats in vars_dict.items():
                row = {'entity': entity, 'variable': var}
                row.update(stats)
                rows.append(row)
        
        df_stats = pd.DataFrame(rows)
        df_stats.to_excel(filepath, index=False)
        print(f"Estatísticas salvas em: {filepath}")
    
    def _save_latex_tables(self, client_stats, server_stats):
        """Gera tabelas formatadas para LaTeX"""
        # Tabela resumida de clientes
        client_summary = []
        for client, stats in client_stats.items():
            row = {
                'Cliente': client,
                'Throughput Down (média)': f"{stats['download_throughput_bps']['mean']:.2e}",
                'RTT Down (média)': f"{stats['rtt_download_sec']['mean']:.2e}",
                'Throughput Up (média)': f"{stats['upload_throughput_bps']['mean']:.2e}",
                'RTT Up (média)': f"{stats['rtt_upload_sec']['mean']:.2e}"
            }
            client_summary.append(row)
        
        df_client = pd.DataFrame(client_summary)
        latex_table = df_client.to_latex(index=False, escape=False)
        
        with open('results/tables/client_summary_latex.txt', 'w') as f:
            f.write(latex_table)
        
        print("Tabelas LaTeX geradas em results/tables/")
    
    def select_contrasting_clients(self, client_stats):
        """Seleciona dois clientes com comportamentos contrastantes"""
        print("\nSelecionando clientes contrastantes...")
        
        # Critério: maior vs menor RTT médio de download
        rtt_means = {client: stats['rtt_download_sec']['mean'] 
                    for client, stats in client_stats.items()}
        
        client_max_rtt = max(rtt_means, key=rtt_means.get)
        client_min_rtt = min(rtt_means, key=rtt_means.get)
        
        print(f"Cliente selecionado (maior RTT): {client_max_rtt}")
        print(f"Cliente selecionado (menor RTT): {client_min_rtt}")
        
        return client_max_rtt, client_min_rtt
    
    def generate_eda_plots(self, clients):
        """Gera todos os gráficos da análise exploratória"""
        print("\nGerando gráficos exploratórios...")
        
        for client in clients:
            client_data = self.df[self.df['client'] == client]
            
            # 1. Boxplots
            self._plot_boxplots(client_data, client)
            
            # 2. Histogramas
            self._plot_histograms(client_data, client)
            
            # 3. Scatter plots
            self._plot_scatter(client_data, client)
    
    def _plot_boxplots(self, data, client):
        """Gera boxplots para todas as variáveis"""
        fig, axes = plt.subplots(2, 3, figsize=FIGSIZE_LARGE)
        fig.suptitle(f'Boxplots - Cliente {client}', fontsize=16, fontweight='bold')
        
        variables = [
            ('download_throughput_bps', 'Throughput Down (bps)'),
            ('upload_throughput_bps', 'Throughput Up (bps)'),
            ('rtt_download_sec', 'RTT Down (s)'),
            ('rtt_upload_sec', 'RTT Up (s)'),
            ('packet_loss_fraction', 'Perda de Pacotes (fração)')
        ]
        
        for idx, (var, label) in enumerate(variables):
            ax = axes[idx // 3, idx % 3]
            if var in data.columns:
                ax.boxplot(data[var].dropna())
                ax.set_ylabel(label)
                ax.grid(True, alpha=0.3)
        
        # Remove subplot extra
        fig.delaxes(axes[1, 2])
        
        plt.tight_layout()
        plt.savefig(f'results/figures/boxplots_client_{client}.png', dpi=DPI, bbox_inches='tight')
        plt.close()
    
    def _plot_histograms(self, data, client):
        """Gera histogramas para todas as variáveis"""
        fig, axes = plt.subplots(2, 3, figsize=FIGSIZE_LARGE)
        fig.suptitle(f'Histogramas - Cliente {client}', fontsize=16, fontweight='bold')
        
        variables = [
            ('download_throughput_bps', 'Throughput Down (bps)'),
            ('upload_throughput_bps', 'Throughput Up (bps)'),
            ('rtt_download_sec', 'RTT Down (s)'),
            ('rtt_upload_sec', 'RTT Up (s)'),
            ('packet_loss_fraction', 'Perda de Pacotes (fração)')
        ]
        
        for idx, (var, label) in enumerate(variables):
            ax = axes[idx // 3, idx % 3]
            if var in data.columns:
                values = data[var].dropna()
                ax.hist(values, bins=30, edgecolor='black', alpha=0.7)
                ax.set_xlabel(label)
                ax.set_ylabel('Frequência')
                ax.grid(True, alpha=0.3)
        
        fig.delaxes(axes[1, 2])
        
        plt.tight_layout()
        plt.savefig(f'results/figures/histograms_client_{client}.png', dpi=DPI, bbox_inches='tight')
        plt.close()
    
    def _plot_scatter(self, data, client):
        """Gera scatter plots RTT vs Throughput"""
        fig, axes = plt.subplots(1, 2, figsize=FIGSIZE_MEDIUM)
        fig.suptitle(f'RTT vs Throughput - Cliente {client}', fontsize=16, fontweight='bold')
        
        # Download
        axes[0].scatter(data['rtt_download_sec'], data['download_throughput_bps'], 
                       alpha=0.5, s=20)
        axes[0].set_xlabel('RTT Download (s)')
        axes[0].set_ylabel('Throughput Download (bps)')
        axes[0].grid(True, alpha=0.3)
        
        # Upload
        axes[1].scatter(data['rtt_upload_sec'], data['upload_throughput_bps'], 
                       alpha=0.5, s=20, color='orange')
        axes[1].set_xlabel('RTT Upload (s)')
        axes[1].set_ylabel('Throughput Upload (bps)')
        axes[1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(f'results/figures/scatter_client_{client}.png', dpi=DPI, bbox_inches='tight')
        plt.close()
    
    def fit_mle(self, client):
        """Ajusta modelos por MLE"""
        print(f"\nAjustando modelos MLE para cliente {client}...")
        
        client_data = self.df[self.df['client'] == client]
        mle_results = {}
        
        # 1. Throughput Download - Gamma
        mle_results['download_throughput'] = self._fit_gamma_mle(
            client_data['download_throughput_bps'].dropna(), 'Download Throughput')
        
        # 2. Throughput Upload - Gamma
        mle_results['upload_throughput'] = self._fit_gamma_mle(
            client_data['upload_throughput_bps'].dropna(), 'Upload Throughput')
        
        # 3. RTT Download - Normal
        mle_results['rtt_download'] = self._fit_normal_mle(
            client_data['rtt_download_sec'].dropna(), 'RTT Download')
        
        # 4. RTT Upload - Normal
        mle_results['rtt_upload'] = self._fit_normal_mle(
            client_data['rtt_upload_sec'].dropna(), 'RTT Upload')
        
        # 5. Packet Loss - Beta
        mle_results['packet_loss'] = self._fit_beta_mle(
            client_data['packet_loss_fraction'].dropna(), 'Packet Loss')
        
        # Salvar resultados
        self._save_mle_results(mle_results, client)
        
        # Gerar gráficos de ajuste
        self._plot_mle_fits(client_data, mle_results, client)
        
        return mle_results
    
    def _fit_gamma_mle(self, data, name):
        """Ajusta distribuição Gamma por MLE"""
        # scipy usa (shape, loc, scale) onde scale = 1/rate
        shape, loc, scale = stats.gamma.fit(data, floc=0)
        rate = 1 / scale
        
        return {
            'distribution': 'Gamma',
            'shape': shape,
            'rate': rate,
            'scale': scale,
            'mean': shape * scale,
            'var': shape * scale**2,
            'data': data,
            'name': name
        }
    
    def _fit_normal_mle(self, data, name):
        """Ajusta distribuição Normal por MLE"""
        mu, sigma = stats.norm.fit(data)
        
        return {
            'distribution': 'Normal',
            'mu': mu,
            'sigma': sigma,
            'var': sigma**2,
            'data': data,
            'name': name
        }
    
    def _fit_beta_mle(self, data, name):
        """Ajusta distribuição Beta por MLE"""
        # Remover valores exatamente 0 ou 1
        data_clean = data[(data > 0) & (data < 1)]
        
        if len(data_clean) < 10:
            print(f"Aviso: poucos dados válidos para {name}")
            return None
        
        a, b, loc, scale = stats.beta.fit(data_clean, floc=0, fscale=1)
        
        return {
            'distribution': 'Beta',
            'alpha': a,
            'beta': b,
            'mean': a / (a + b),
            'var': (a * b) / ((a + b)**2 * (a + b + 1)),
            'data': data,
            'name': name
        }
    
    def _save_mle_results(self, results, client):
        """Salva resultados MLE em Excel"""
        rows = []
        for var, res in results.items():
            if res is None:
                continue
            row = {
                'variable': var,
                'distribution': res['distribution'],
                'client': client
            }
            # Adicionar parâmetros específicos
            for key in ['shape', 'rate', 'scale', 'mu', 'sigma', 'alpha', 'beta', 'mean', 'var']:
                if key in res:
                    row[key] = res[key]
            rows.append(row)
        
        df_mle = pd.DataFrame(rows)
        df_mle.to_excel(f'results/tables/mle_results_client_{client}.xlsx', index=False)
        print(f"Resultados MLE salvos para cliente {client}")
    
    def _plot_mle_fits(self, data, mle_results, client):
        """Gera gráficos de ajuste MLE e QQ-plots"""
        variables = ['download_throughput', 'upload_throughput', 
                    'rtt_download', 'rtt_upload', 'packet_loss']
        
        fig, axes = plt.subplots(2, 5, figsize=(20, 8))
        fig.suptitle(f'Ajuste MLE e QQ-Plots - Cliente {client}', fontsize=16)
        
        for idx, var in enumerate(variables):
            if var not in mle_results or mle_results[var] is None:
                continue
            
            res = mle_results[var]
            obs_data = res['data']
            
            # Histogram + densidade ajustada
            ax1 = axes[0, idx]
            ax1.hist(obs_data, bins=30, density=True, alpha=0.6, edgecolor='black')
            
            x = np.linspace(obs_data.min(), obs_data.max(), 200)
            
            if res['distribution'] == 'Gamma':
                pdf = stats.gamma.pdf(x, res['shape'], scale=res['scale'])
            elif res['distribution'] == 'Normal':
                pdf = stats.norm.pdf(x, res['mu'], res['sigma'])
            elif res['distribution'] == 'Beta':
                pdf = stats.beta.pdf(x, res['alpha'], res['beta'])
            
            ax1.plot(x, pdf, 'r-', lw=2, label='MLE fit')
            ax1.set_title(res['name'])
            ax1.legend()
            ax1.grid(True, alpha=0.3)
            
            # QQ-plot
            ax2 = axes[1, idx]
            if res['distribution'] == 'Gamma':
                stats.probplot(obs_data, dist=stats.gamma(res['shape'], scale=res['scale']), 
                             plot=ax2)
            elif res['distribution'] == 'Normal':
                stats.probplot(obs_data, dist=stats.norm(res['mu'], res['sigma']), 
                             plot=ax2)
            elif res['distribution'] == 'Beta':
                stats.probplot(obs_data, dist=stats.beta(res['alpha'], res['beta']), 
                             plot=ax2)
            ax2.set_title(f'QQ-Plot {res["name"]}')
            ax2.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(f'results/figures/mle_fits_client_{client}.png', dpi=DPI, bbox_inches='tight')
        plt.close()
    
    def bayesian_inference(self, client, mle_results):
        """Realiza inferência Bayesiana completa"""
        print(f"\nInferência Bayesiana para cliente {client}...")
        
        client_data = self.df[self.df['client'] == client]
        
        # Dividir em treino (70%) e teste (30%)
        train_size = int(0.7 * len(client_data))
        train_data = client_data.iloc[:train_size]
        test_data = client_data.iloc[train_size:]
        
        bayes_results = {}
        
        # 1. RTT Download - Normal-Normal
        bayes_results['rtt_download'] = self._bayes_normal_normal(
            train_data['rtt_download_sec'].dropna(),
            test_data['rtt_download_sec'].dropna(),
            mle_results['rtt_download']['sigma']**2,
            'RTT Download'
        )
        
        # 2. RTT Upload - Normal-Normal
        bayes_results['rtt_upload'] = self._bayes_normal_normal(
            train_data['rtt_upload_sec'].dropna(),
            test_data['rtt_upload_sec'].dropna(),
            mle_results['rtt_upload']['sigma']**2,
            'RTT Upload'
        )
        
        # 3. Throughput Download - Gamma-Gamma
        bayes_results['download_throughput'] = self._bayes_gamma_gamma(
            train_data['download_throughput_bps'].dropna(),
            test_data['download_throughput_bps'].dropna(),
            mle_results['download_throughput']['shape'],
            'Download Throughput'
        )
        
        # 4. Throughput Upload - Gamma-Gamma
        bayes_results['upload_throughput'] = self._bayes_gamma_gamma(
            train_data['upload_throughput_bps'].dropna(),
            test_data['upload_throughput_bps'].dropna(),
            mle_results['upload_throughput']['shape'],
            'Upload Throughput'
        )
        
        # 5. Packet Loss - Beta-Binomial
        bayes_results['packet_loss'] = self._bayes_beta_binomial(
            train_data['packet_loss_fraction'].dropna(),
            test_data['packet_loss_fraction'].dropna(),
            'Packet Loss'
        )
        
        # Salvar resultados
        self._save_bayes_results(bayes_results, client)
        
        # Gerar gráficos
        self._plot_bayes_predictive(bayes_results, client)
        
        # Comparação MLE vs Bayes
        self._compare_mle_bayes(mle_results, bayes_results, client)
        
        return bayes_results
    
    def _bayes_normal_normal(self, train, test, sigma2_known, name):
        """Inferência Bayesiana Normal-Normal"""
        n = len(train)
        r_bar = train.mean()
        
        # Prior fracamente informativo
        mu0 = r_bar  # centrado na média observada
        tau0_2 = sigma2_known * 10  # prior vaga
        
        # Posterior
        tau_n_2 = 1 / (1/tau0_2 + n/sigma2_known)
        mu_n = tau_n_2 * (mu0/tau0_2 + n*r_bar/sigma2_known)
        
        # Predictive posterior
        pred_mean = mu_n
        pred_var = sigma2_known + tau_n_2
        
        return {
            'model': 'Normal-Normal',
            'prior': {'mu0': mu0, 'tau0_2': tau0_2},
            'posterior': {'mu_n': mu_n, 'tau_n_2': tau_n_2},
            'predictive': {'mean': pred_mean, 'var': pred_var},
            'test_mean': test.mean(),
            'test_var': test.var(),
            'train_data': train,
            'test_data': test,
            'name': name
        }
    
    def _bayes_gamma_gamma(self, train, test, k_known, name):
        """Inferência Bayesiana Gamma-Gamma"""
        n = len(train)
        sum_y = train.sum()
        
        # Prior fracamente informativo
        a0 = 2  # prior vago
        b0 = 1  # prior vago
        
        # Posterior
        a_n = a0 + n * k_known
        b_n = b0 + sum_y
        
        # Predictive (Beta-Prime escalada)
        if a_n > 1:
            pred_mean = k_known * b_n / (a_n - 1)
        else:
            pred_mean = np.nan
        
        if a_n > 2:
            pred_var = (k_known * (k_known + a_n - 1) * b_n**2) / ((a_n - 1)**2 * (a_n - 2))
        else:
            pred_var = np.nan
        
        return {
            'model': 'Gamma-Gamma',
            'k_known': k_known,
            'prior': {'a0': a0, 'b0': b0},
            'posterior': {'a_n': a_n, 'b_n': b_n},
            'predictive': {'mean': pred_mean, 'var': pred_var},
            'test_mean': test.mean(),
            'test_var': test.var(),
            'train_data': train,
            'test_data': test,
            'name': name
        }
    
    def _bayes_beta_binomial(self, train, test, name, n_packets=1000):
        """Inferência Bayesiana Beta-Binomial"""
        # Converter frações para contagens
        x_train = (train * n_packets).astype(int)
        n_tot = len(x_train) * n_packets
        x_tot = x_train.sum()
        
        # Prior fracamente informativo
        a0 = 1
        b0 = 1
        
        # Posterior
        a_n = a0 + x_tot
        b_n = b0 + (n_tot - x_tot)
        
        # Predictive
        pred_mean_frac = a_n / (a_n + b_n)
        pred_var_frac = (a_n * b_n) / ((a_n + b_n)**2 * (a_n + b_n + 1))
        
        return {
            'model': 'Beta-Binomial',
            'n_packets': n_packets,
            'prior': {'a0': a0, 'b0': b0},
            'posterior': {'a_n': a_n, 'b_n': b_n},
            'predictive': {'mean': pred_mean_frac, 'var': pred_var_frac},
            'test_mean': test.mean(),
            'test_var': test.var(),
            'train_data': train,
            'test_data': test,
            'name': name
        }
    
    def _save_bayes_results(self, results, client):
        """Salva resultados Bayesianos em Excel"""
        rows = []
        for var, res in results.items():
            row = {
                'variable': var,
                'model': res['model'],
                'client': client,
                'pred_mean': res['predictive']['mean'],
                'pred_var': res['predictive']['var'],
                'test_mean': res['test_mean'],
                'test_var': res['test_var'],
                'diff_mean': abs(res['predictive']['mean'] - res['test_mean']),
                'diff_var': abs(res['predictive']['var'] - res['test_var'])
            }
            rows.append(row)
        
        df_bayes = pd.DataFrame(rows)
        df_bayes.to_excel(f'results/tables/bayes_results_client_{client}.xlsx', index=False)
        print(f"Resultados Bayesianos salvos para cliente {client}")
    
    def _plot_bayes_predictive(self, bayes_results, client):
        """Gera gráficos das distribuições preditivas"""
        fig, axes = plt.subplots(2, 3, figsize=(18, 10))
        fig.suptitle(f'Distribuições Preditivas Posteriores - Cliente {client}', 
                    fontsize=16, fontweight='bold')
        
        variables = ['download_throughput', 'upload_throughput', 
                    'rtt_download', 'rtt_upload', 'packet_loss']
        
        for idx, var in enumerate(variables):
            ax = axes[idx // 3, idx % 3]
            res = bayes_results[var]
            
            # Histograma dos dados de teste
            ax.hist(res['test_data'], bins=30, density=True, alpha=0.5, 
                   label='Dados Teste', edgecolor='black')
            
            # Distribuição preditiva
            x = np.linspace(res['test_data'].min(), res['test_data'].max(), 200)
            
            if res['model'] == 'Normal-Normal':
                pred = stats.norm.pdf(x, res['predictive']['mean'], 
                                     np.sqrt(res['predictive']['var']))
            elif res['model'] == 'Gamma-Gamma':
                # Aproximação pela distribuição ajustada
                pred_mean = res['predictive']['mean']
                pred_var = res['predictive']['var']
                if not np.isnan(pred_mean) and not np.isnan(pred_var):
                    # Usar gamma com parâmetros derivados
                    scale = pred_var / pred_mean
                    shape = pred_mean / scale
                    pred = stats.gamma.pdf(x, shape, scale=scale)
                else:
                    pred = np.zeros_like(x)
            elif res['model'] == 'Beta-Binomial':
                pred = stats.beta.pdf(x, res['posterior']['a_n'], res['posterior']['b_n'])
            
            ax.plot(x, pred, 'r-', lw=2, label='Preditiva Posterior')
            ax.set_title(res['name'])
            ax.legend()
            ax.grid(True, alpha=0.3)
        
        fig.delaxes(axes[1, 2])
        
        plt.tight_layout()
        plt.savefig(f'results/figures/bayes_predictive_client_{client}.png', 
                   dpi=DPI, bbox_inches='tight')
        plt.close()
    
    def _compare_mle_bayes(self, mle_results, bayes_results, client):
        """Compara estimativas MLE vs Bayes"""
        comparison = []
        
        for var in mle_results.keys():
            if var in bayes_results:
                mle = mle_results[var]
                bayes = bayes_results[var]
                
                mle_mean = mle.get('mean', mle.get('mu', np.nan))
                bayes_mean = bayes['predictive']['mean']
                
                comparison.append({
                    'variable': var,
                    'mle_mean': mle_mean,
                    'bayes_mean': bayes_mean,
                    'diff': abs(mle_mean - bayes_mean),
                    'test_mean': bayes['test_mean']
                })
        
        df_comp = pd.DataFrame(comparison)
        df_comp.to_excel(f'results/tables/mle_vs_bayes_client_{client}.xlsx', index=False)
        print(f"Comparação MLE vs Bayes salva para cliente {client}")
    
    def generate_summary_report(self):
        """Gera relatório textual resumido"""
        summary = """
=============================================================
        RESUMO DA ANÁLISE - DADOS NDT
=============================================================

Este resumo contém informações essenciais para a redação do relatório.

ESTRUTURA DE ARQUIVOS GERADOS:
-------------------------------
results/
├── tables/
│   ├── stats_by_client.xlsx          # Estatísticas por cliente
│   ├── stats_by_server.xlsx          # Estatísticas por servidor
│   ├── client_summary_latex.txt      # Tabela LaTeX resumida
│   ├── mle_results_client_X.xlsx     # Parâmetros MLE
│   ├── bayes_results_client_X.xlsx   # Resultados Bayesianos
│   └── mle_vs_bayes_client_X.xlsx    # Comparação
│
└── figures/
    ├── boxplots_client_X.png         # Boxplots
    ├── histograms_client_X.png       # Histogramas
    ├── scatter_client_X.png          # Scatter plots
    ├── mle_fits_client_X.png         # Ajustes MLE + QQ-plots
    └── bayes_predictive_client_X.png # Preditivas Bayesianas

SEÇÕES DO RELATÓRIO:
--------------------
1. Introdução: contextualizar o problema, objetivos, hipóteses

2. Descrição do Dataset: 
   - Usar informações de stats_by_client.xlsx
   - Mencionar número de clientes/servidores
   - Descrever variáveis e unidades

3. Análise Exploratória (EDA):
   - Inserir tabelas de stats_by_client.xlsx (usar LaTeX gerado)
   - Adicionar gráficos: boxplots, histograms, scatter
   - Comentar assimetrias, outliers, correlações
   - Justificar escolha dos modelos (Gamma para throughput, Normal para RTT, Beta para perda)

4. Modelagem e Inferência:
   
   4.1 MLE:
   - Usar mle_results_client_X.xlsx
   - Inserir gráficos de mle_fits_client_X.png
   - Comentar adequação dos modelos (QQ-plots)
   
   4.2 Inferência Bayesiana:
   - Usar bayes_results_client_X.xlsx
   - Inserir gráficos de bayes_predictive_client_X.png
   - Comparar pred_mean vs test_mean
   - Discutir efeito das priors

5. Discussão e Conclusão:
   - Usar mle_vs_bayes_client_X.xlsx
   - Comentar convergência das estimativas
   - Discutir limitações e sugestões

OBSERVAÇÕES PARA O RELATÓRIO:
------------------------------
- Todos os gráficos estão em alta resolução (300 DPI)
- Tabelas LaTeX prontas em client_summary_latex.txt
- Valores em notação científica (usar \\times 10^{n} no LaTeX)
- Comparar clientes contrastantes (maior vs menor RTT)
- Enfatizar: assimetria do throughput, normalidade do RTT, estabilidade da perda

=============================================================
"""
        with open('results/summary.txt', 'w', encoding='utf-8') as f:
            f.write(summary)
        
        print("\n" + "="*60)
        print("Análise completa finalizada!")
        print("="*60)
        print("\nArquivos gerados em: ./results/")
        print("\nPróximos passos:")
        print("1. Revise os arquivos em results/tables/")
        print("2. Visualize os gráficos em results/figures/")
        print("3. Leia results/summary.txt para orientações sobre o relatório")
        print("4. Use as tabelas LaTeX geradas para o documento final")


def main():
    """Função principal - executa toda a análise"""
    
    # Caminho do arquivo CSV
    csv_path = 'ndt_tests_corrigido.csv'
    
    # Verificar se o arquivo existe
    if not os.path.exists(csv_path):
        print(f"ERRO: Arquivo {csv_path} não encontrado!")
        print("Por favor, coloque o arquivo ndt_tests_tratado.csv no mesmo diretório do script.")
        return
    
    # Criar analisador
    analyzer = NDTAnalyzer(csv_path)
    
    # 1. Carregar e processar dados
    analyzer.load_and_preprocess()
    
    # 2. Análise Exploratória
    client_stats, server_stats = analyzer.compute_descriptive_stats()
    
    # 3. Selecionar clientes contrastantes
    client1, client2 = analyzer.select_contrasting_clients(client_stats)
    selected_clients = [client1, client2]
    
    # 4. Gerar gráficos exploratórios
    analyzer.generate_eda_plots(selected_clients)
    
    # 5. Para cada cliente: MLE e Inferência Bayesiana
    for client in selected_clients:
        # MLE
        mle_results = analyzer.fit_mle(client)
        
        # Inferência Bayesiana
        bayes_results = analyzer.bayesian_inference(client, mle_results)
    
    # 6. Gerar relatório resumido
    analyzer.generate_summary_report()


if __name__ == "__main__":
    main()