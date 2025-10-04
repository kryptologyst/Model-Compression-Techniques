"""
Web UI for Model Compression Visualization
A modern dashboard built with Dash for visualizing compression results and model comparison.
"""

import dash
from dash import dcc, html, Input, Output, State, callback_context
import plotly.graph_objs as go
import plotly.express as px
import pandas as pd
import json
from pathlib import Path
from typing import Dict, List, Any
import logging

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class CompressionDashboard:
    """Dashboard for visualizing model compression results."""
    
    def __init__(self, db_path: str = "model_metrics.json"):
        self.db_path = Path(db_path)
        self.app = dash.Dash(__name__)
        self.setup_layout()
        self.setup_callbacks()
    
    def load_data(self) -> pd.DataFrame:
        """Load metrics data from database."""
        if not self.db_path.exists():
            return pd.DataFrame()
        
        try:
            with open(self.db_path, 'r') as f:
                data = json.load(f)
            return pd.DataFrame(data)
        except Exception as e:
            logger.error(f"Error loading data: {e}")
            return pd.DataFrame()
    
    def setup_layout(self):
        """Setup the dashboard layout."""
        self.app.layout = html.Div([
            # Header
            html.Div([
                html.H1("🧠 Model Compression Dashboard", 
                       style={'textAlign': 'center', 'color': '#2c3e50', 'marginBottom': '30px'}),
                html.P("Visualize and compare different model compression techniques",
                      style={'textAlign': 'center', 'color': '#7f8c8d', 'fontSize': '18px'})
            ]),
            
            # Control Panel
            html.Div([
                html.Div([
                    html.Label("Select Compression Technique:", style={'fontWeight': 'bold'}),
                    dcc.Dropdown(
                        id='technique-dropdown',
                        options=[
                            {'label': 'All Techniques', 'value': 'all'},
                            {'label': 'Original', 'value': 'original'},
                            {'label': 'Pruning', 'value': 'pruning'},
                            {'label': 'Quantization', 'value': 'quantization'},
                            {'label': 'Distillation', 'value': 'distillation'}
                        ],
                        value='all',
                        style={'marginBottom': '20px'}
                    )
                ], style={'width': '30%', 'display': 'inline-block', 'marginRight': '5%'}),
                
                html.Div([
                    html.Label("Refresh Data:", style={'fontWeight': 'bold'}),
                    html.Br(),
                    html.Button("🔄 Refresh", id='refresh-button', n_clicks=0,
                              style={'backgroundColor': '#3498db', 'color': 'white', 'border': 'none',
                                    'padding': '10px 20px', 'borderRadius': '5px', 'cursor': 'pointer'})
                ], style={'width': '20%', 'display': 'inline-block', 'marginRight': '5%'}),
                
                html.Div([
                    html.Label("Run New Experiment:", style={'fontWeight': 'bold'}),
                    html.Br(),
                    html.Button("🚀 Run Experiment", id='run-experiment-button', n_clicks=0,
                              style={'backgroundColor': '#e74c3c', 'color': 'white', 'border': 'none',
                                    'padding': '10px 20px', 'borderRadius': '5px', 'cursor': 'pointer'})
                ], style={'width': '20%', 'display': 'inline-block'})
            ], style={'backgroundColor': '#ecf0f1', 'padding': '20px', 'borderRadius': '10px',
                     'marginBottom': '30px'}),
            
            # Metrics Summary Cards
            html.Div(id='metrics-cards'),
            
            # Charts Section
            html.Div([
                # Accuracy vs Compression Ratio
                html.Div([
                    dcc.Graph(id='accuracy-compression-chart')
                ], style={'width': '48%', 'display': 'inline-block', 'marginRight': '2%'}),
                
                # Model Size Comparison
                html.Div([
                    dcc.Graph(id='model-size-chart')
                ], style={'width': '48%', 'display': 'inline-block'})
            ], style={'marginBottom': '30px'}),
            
            # Performance Metrics
            html.Div([
                html.Div([
                    dcc.Graph(id='inference-time-chart')
                ], style={'width': '48%', 'display': 'inline-block', 'marginRight': '2%'}),
                
                html.Div([
                    dcc.Graph(id='compression-ratio-chart')
                ], style={'width': '48%', 'display': 'inline-block'})
            ], style={'marginBottom': '30px'}),
            
            # Detailed Results Table
            html.Div([
                html.H3("Detailed Results", style={'textAlign': 'center', 'marginBottom': '20px'}),
                html.Div(id='results-table')
            ]),
            
            # Hidden div to store data
            html.Div(id='data-store', style={'display': 'none'}),
            
            # Status messages
            html.Div(id='status-message', style={'marginTop': '20px', 'textAlign': 'center'})
        ], style={'padding': '20px', 'fontFamily': 'Arial, sans-serif'})
    
    def setup_callbacks(self):
        """Setup dashboard callbacks."""
        
        @self.app.callback(
            [Output('data-store', 'children'),
             Output('status-message', 'children')],
            [Input('refresh-button', 'n_clicks'),
             Input('run-experiment-button', 'n_clicks')]
        )
        def update_data(refresh_clicks, experiment_clicks):
            """Update data based on button clicks."""
            ctx = callback_context
            if not ctx.triggered:
                return json.dumps(self.load_data().to_dict('records')), ""
            
            button_id = ctx.triggered[0]['prop_id'].split('.')[0]
            
            if button_id == 'refresh-button':
                data = self.load_data()
                if data.empty:
                    return json.dumps([]), html.Div("No data available. Run an experiment first.", 
                                                  style={'color': '#e74c3c'})
                return json.dumps(data.to_dict('records')), html.Div("Data refreshed successfully!", 
                                                                    style={'color': '#27ae60'})
            
            elif button_id == 'run-experiment-button':
                try:
                    # Import and run the compression experiment
                    from 0154 import CompressionEngine, CompressionConfig
                    
                    config = CompressionConfig(epochs=2)  # Reduced for demo
                    engine = CompressionEngine(config)
                    results = engine.run_compression_experiment()
                    
                    # Load updated data
                    data = self.load_data()
                    return json.dumps(data.to_dict('records')), html.Div("Experiment completed successfully!", 
                                                                        style={'color': '#27ae60'})
                except Exception as e:
                    logger.error(f"Error running experiment: {e}")
                    return json.dumps([]), html.Div(f"Error running experiment: {str(e)}", 
                                                  style={'color': '#e74c3c'})
            
            return json.dumps([]), ""
        
        @self.app.callback(
            Output('metrics-cards', 'children'),
            [Input('data-store', 'children')]
        )
        def update_metrics_cards(data_json):
            """Update metrics summary cards."""
            if not data_json:
                return html.Div("No data available")
            
            data = pd.DataFrame(json.loads(data_json))
            if data.empty:
                return html.Div("No data available")
            
            # Calculate summary metrics
            latest_data = data.groupby('technique').last().reset_index()
            
            cards = []
            for _, row in latest_data.iterrows():
                card = html.Div([
                    html.H4(row['technique'].title(), style={'margin': '0', 'color': '#2c3e50'}),
                    html.P(f"Accuracy: {row['accuracy']:.3f}", style={'margin': '5px 0', 'fontSize': '14px'}),
                    html.P(f"Size: {row['model_size_mb']:.2f} MB", style={'margin': '5px 0', 'fontSize': '14px'}),
                    html.P(f"Compression: {row['compression_ratio']:.2f}x", style={'margin': '5px 0', 'fontSize': '14px'}),
                    html.P(f"Inference: {row['inference_time_ms']:.2f} ms", style={'margin': '5px 0', 'fontSize': '14px'})
                ], style={'backgroundColor': '#ffffff', 'padding': '15px', 'borderRadius': '8px',
                         'boxShadow': '0 2px 4px rgba(0,0,0,0.1)', 'margin': '10px',
                         'borderLeft': f'4px solid {self.get_technique_color(row["technique"])}'})
                cards.append(card)
            
            return html.Div(cards, style={'display': 'flex', 'flexWrap': 'wrap', 'justifyContent': 'space-around'})
        
        @self.app.callback(
            [Output('accuracy-compression-chart', 'figure'),
             Output('model-size-chart', 'figure'),
             Output('inference-time-chart', 'figure'),
             Output('compression-ratio-chart', 'figure')],
            [Input('data-store', 'children'),
             Input('technique-dropdown', 'value')]
        )
        def update_charts(data_json, selected_technique):
            """Update all charts based on data and selected technique."""
            if not data_json:
                empty_fig = go.Figure()
                empty_fig.add_annotation(text="No data available", xref="paper", yref="paper",
                                       x=0.5, y=0.5, showarrow=False)
                return empty_fig, empty_fig, empty_fig, empty_fig
            
            data = pd.DataFrame(json.loads(data_json))
            if data.empty:
                empty_fig = go.Figure()
                empty_fig.add_annotation(text="No data available", xref="paper", yref="paper",
                                       x=0.5, y=0.5, showarrow=False)
                return empty_fig, empty_fig, empty_fig, empty_fig
            
            # Filter data by technique
            if selected_technique != 'all':
                data = data[data['technique'] == selected_technique]
            
            # Accuracy vs Compression Ratio
            acc_comp_fig = px.scatter(data, x='compression_ratio', y='accuracy', 
                                    color='technique', size='model_size_mb',
                                    title='Accuracy vs Compression Ratio',
                                    hover_data=['inference_time_ms', 'model_size_mb'])
            acc_comp_fig.update_layout(template='plotly_white')
            
            # Model Size Comparison
            size_fig = px.bar(data.groupby('technique')['model_size_mb'].last().reset_index(),
                            x='technique', y='model_size_mb',
                            title='Model Size Comparison (MB)',
                            color='technique')
            size_fig.update_layout(template='plotly_white', showlegend=False)
            
            # Inference Time
            time_fig = px.bar(data.groupby('technique')['inference_time_ms'].last().reset_index(),
                            x='technique', y='inference_time_ms',
                            title='Inference Time Comparison (ms)',
                            color='technique')
            time_fig.update_layout(template='plotly_white', showlegend=False)
            
            # Compression Ratio
            comp_fig = px.bar(data.groupby('technique')['compression_ratio'].last().reset_index(),
                            x='technique', y='compression_ratio',
                            title='Compression Ratio Comparison',
                            color='technique')
            comp_fig.update_layout(template='plotly_white', showlegend=False)
            
            return acc_comp_fig, size_fig, time_fig, comp_fig
        
        @self.app.callback(
            Output('results-table', 'children'),
            [Input('data-store', 'children'),
             Input('technique-dropdown', 'value')]
        )
        def update_results_table(data_json, selected_technique):
            """Update results table."""
            if not data_json:
                return html.Div("No data available")
            
            data = pd.DataFrame(json.loads(data_json))
            if data.empty:
                return html.Div("No data available")
            
            # Filter data by technique
            if selected_technique != 'all':
                data = data[data['technique'] == selected_technique]
            
            # Format data for table
            table_data = data[['technique', 'accuracy', 'model_size_mb', 'inference_time_ms', 
                             'compression_ratio', 'timestamp']].copy()
            table_data['accuracy'] = table_data['accuracy'].round(4)
            table_data['model_size_mb'] = table_data['model_size_mb'].round(2)
            table_data['inference_time_ms'] = table_data['inference_time_ms'].round(2)
            table_data['compression_ratio'] = table_data['compression_ratio'].round(2)
            table_data['timestamp'] = pd.to_datetime(table_data['timestamp']).dt.strftime('%Y-%m-%d %H:%M:%S')
            
            return html.Table([
                html.Thead([
                    html.Tr([html.Th(col.replace('_', ' ').title()) for col in table_data.columns])
                ]),
                html.Tbody([
                    html.Tr([html.Td(str(val)) for val in row]) for _, row in table_data.iterrows()
                ])
            ], style={'width': '100%', 'borderCollapse': 'collapse', 'marginTop': '20px'})
    
    def get_technique_color(self, technique: str) -> str:
        """Get color for technique."""
        colors = {
            'original': '#3498db',
            'pruning': '#e74c3c',
            'quantization': '#f39c12',
            'distillation': '#27ae60'
        }
        return colors.get(technique, '#95a5a6')
    
    def run(self, debug: bool = True, port: int = 8050):
        """Run the dashboard."""
        logger.info(f"Starting dashboard on port {port}")
        self.app.run_server(debug=debug, port=port)

def main():
    """Main function to run the dashboard."""
    dashboard = CompressionDashboard()
    dashboard.run(debug=True, port=8050)

if __name__ == "__main__":
    main()
