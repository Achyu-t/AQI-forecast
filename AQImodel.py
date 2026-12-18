import torch.nn as nn 

class AQILSTM(nn.Module):

    def __init__(self , input_size , hidden_size , output_size , num_layers = 1 , dropout = 0.2):

        super().__init__()

        self.lstm = nn.LSTM(input_size , hidden_size , num_layers , batch_first = True)
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden_size , output_size)

    def forward(self, x ) : 
        lstm_out , (h,c) = self.lstm(x)
        last = lstm_out[: , -1 , :]
        last = self.dropout(last)
        return self.fc(last)