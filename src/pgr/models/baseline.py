from __future__ import annotations
import torch
from torch_geometric.utils import scatter

tgScatter = scatter
from torch_geometric.nn import MessagePassing


class SimpleMLP(torch.nn.Module):
    def __init__(self, input_width, hidden_width, hidden_depth, output_width):
        super().__init__()
        self.hidden_depth = hidden_depth
        self.lin_first = torch.nn.Linear(input_width, hidden_width, dtype=torch.float32)
        if hidden_depth > 1:
            self.lin_between = torch.nn.ModuleList(
                [
                    torch.nn.Linear(hidden_width, hidden_width, dtype=torch.float32)
                    for i in range(hidden_depth - 1)
                ]
            )
        self.lin_last = torch.nn.Linear(hidden_width, output_width, dtype=torch.float32)
        self.ActFunc = torch.nn.ReLU()

    def forward(self, x):
        x = self.lin_first(x)
        x = self.ActFunc(x)
        if self.hidden_depth > 1:
            for layer in self.lin_between:
                skip = x
                x = layer(x)
                x = torch.add(self.ActFunc(x), skip)
        x = self.lin_last(x)
        return x


class Processor(MessagePassing):
    def __init__(
        self,
        NodalEmbedDim,
        EdgeEmbedDim,
        EdgeEmbedDim_WldSp,
        MLP_Phi_Width,
        MLP_Phi_Depth,
        MLP_Phi_Width_WldSp,
        MLP_Phi_Depth_WldSp,
        MLP_Gamma_Width,
        MLP_Gamma_Depth,
        MessageDim,
        MessageDim_WldSp,
    ):
        super().__init__(aggr="add", flow="source_to_target")
        self.phiNN = SimpleMLP(
            2 * NodalEmbedDim + EdgeEmbedDim, MLP_Phi_Width, MLP_Phi_Depth, MessageDim
        )
        self.phiNN_WldSp = SimpleMLP(
            2 * NodalEmbedDim + EdgeEmbedDim_WldSp,
            MLP_Phi_Width_WldSp,
            MLP_Phi_Depth_WldSp,
            MessageDim_WldSp,
        )
        self.gammaNN_New = SimpleMLP(
            NodalEmbedDim + MessageDim + MessageDim_WldSp,
            MLP_Gamma_Width,
            MLP_Gamma_Depth,
            NodalEmbedDim,
        )
        self.Message_ij = None
        self.MessageWldSp_ij = None

    def forward(
        self,
        x,
        edge_feature_ji,
        edge_feature_ij,
        edge_index,
        edge_feature_ji_WrldSp,
        edge_feature_ij_WrldSp,
        edge_index_WrldSp,
    ):
        (Msg_ij, MsgWldSp_ij) = self.messageNew(
            NodalFeatures=x,
            EdgeIndex=edge_index,
            EdgeIndexWldSp=edge_index_WrldSp,
            EdgeFeatures_ij=edge_feature_ij,
            EdgeFeatures_ji=edge_feature_ji,
            EdgeFeatures_ij_WldSp=edge_feature_ij_WrldSp,
            EdgeFeatures_ji_WldSp=edge_feature_ji_WrldSp,
        )
        edge_feature_ij = torch.add(edge_feature_ij, Msg_ij)
        edge_feature_ji = torch.add(edge_feature_ji, Msg_ij, alpha=-1)
        edge_feature_ij_WrldSp = torch.add(edge_feature_ij_WrldSp, MsgWldSp_ij)
        edge_feature_ji_WrldSp = torch.add(edge_feature_ji_WrldSp, MsgWldSp_ij, alpha=-1)
        (AggrMsg_MshSp, AggrMsg_WldSp) = self.aggregateNew(
            EdgeIndex_MshSp=edge_index,
            EdgeIndex_WldSp=edge_index_WrldSp,
            Src_Msg_ij=Msg_ij,
            Src_MsgWldSp_ij=MsgWldSp_ij,
            x_size0=x.size(0),
        )
        x = self.updateNew(x=x, AggrMsgMshSp=AggrMsg_MshSp, AggrMsgWldSp=AggrMsg_WldSp)
        return (
            x,
            edge_feature_ij,
            edge_feature_ji,
            edge_feature_ij_WrldSp,
            edge_feature_ji_WrldSp,
        )

    def messageNew(
        self,
        NodalFeatures,
        EdgeIndex,
        EdgeIndexWldSp,
        EdgeFeatures_ij,
        EdgeFeatures_ji,
        EdgeFeatures_ij_WldSp,
        EdgeFeatures_ji_WldSp,
    ):
        NodalFeatures_i_MshSp = NodalFeatures[EdgeIndex[0, :], :]
        NodalFeatures_j_MshSp = NodalFeatures[EdgeIndex[1, :], :]
        NodalFeatures_i_WldSp = NodalFeatures[EdgeIndexWldSp[0, :], :]
        NodalFeatures_j_WldSp = NodalFeatures[EdgeIndexWldSp[1, :], :]
        input_phi_ji_MshSp = torch.cat(
            (NodalFeatures_i_MshSp, NodalFeatures_j_MshSp, EdgeFeatures_ij), dim=1
        )
        input_phi_ij_MshSp = torch.cat(
            (NodalFeatures_j_MshSp, NodalFeatures_i_MshSp, EdgeFeatures_ji), dim=1
        )
        input_phi_ji_WldSp = torch.cat(
            (NodalFeatures_i_WldSp, NodalFeatures_j_WldSp, EdgeFeatures_ij_WldSp), dim=1
        )
        input_phi_ij_WldSp = torch.cat(
            (NodalFeatures_j_WldSp, NodalFeatures_i_WldSp, EdgeFeatures_ji_WldSp), dim=1
        )
        message_ji_hat_MshSp = self.phiNN(input_phi_ji_MshSp)
        message_ij_hat_MshSp = self.phiNN(input_phi_ij_MshSp)
        message_ji_hat_WldSp = self.phiNN_WldSp(input_phi_ji_WldSp)
        message_ij_hat_WldSp = self.phiNN_WldSp(input_phi_ij_WldSp)
        Message_ij = torch.mul(
            torch.add(message_ij_hat_MshSp, message_ji_hat_MshSp, alpha=-1), 0.5
        )
        MessageWldSp_ij = torch.mul(
            torch.add(message_ij_hat_WldSp, message_ji_hat_WldSp, alpha=-1), 0.5
        )
        return (Message_ij, MessageWldSp_ij)

    def aggregateNew(
        self, EdgeIndex_MshSp, EdgeIndex_WldSp, Src_Msg_ij, Src_MsgWldSp_ij, x_size0
    ):
        AggregatedMsg_MshSp = tgScatter(
            src=Src_Msg_ij, index=EdgeIndex_MshSp[1], dim=0, dim_size=x_size0, reduce="sum"
        )
        AggregatedMsg_WldSp = tgScatter(
            src=Src_MsgWldSp_ij, index=EdgeIndex_WldSp[1], dim=0, dim_size=x_size0, reduce="sum"
        )
        return (AggregatedMsg_MshSp, AggregatedMsg_WldSp)

    def updateNew(self, x, AggrMsgMshSp, AggrMsgWldSp):
        input_gamma = torch.cat((x, AggrMsgMshSp, AggrMsgWldSp), dim=1)
        updated_nodal_feature = self.gammaNN_New(input_gamma)
        return updated_nodal_feature


class GNN(torch.nn.Module):
    def __init__(self, NetArchParam, TrainStats, CollRadius):
        super().__init__()
        assert len(NetArchParam) == 28
        NodalFeatDim = NetArchParam[0]
        EdgeFeatDim = NetArchParam[1]
        NodalEmbedDim = NetArchParam[2]
        EdgeEmbedDim = NetArchParam[3]
        MLP_NodalEnc_Width = NetArchParam[4]
        MLP_NodalEnc_Depth = NetArchParam[5]
        MLP_EdgeEnc_Width = NetArchParam[6]
        MLP_EdgeEnc_Depth = NetArchParam[7]
        MLP_Phi_Width = NetArchParam[8]
        MLP_Phi_Depth = NetArchParam[9]
        MLP_Gamma_Width = NetArchParam[10]
        MLP_Gamma_Depth = NetArchParam[11]
        MsgPassRounds = NetArchParam[12]
        MLP_Dec_Width = NetArchParam[13]
        MLP_Dec_Depth = NetArchParam[14]
        NumOutputs = NetArchParam[15]
        GraphFeatDim = NetArchParam[16]
        MessageDim = NetArchParam[17]
        GraphEmbedDim = NetArchParam[18]
        MLP_GraphEnc_Width = NetArchParam[19]
        MLP_GraphEnc_Depth = NetArchParam[20]
        EdgeFeatDim_WldSp = NetArchParam[21]
        EdgeEmbedDim_WldSp = NetArchParam[22]
        MLP_EdgeEnc_Width_WldSp = NetArchParam[23]
        MLP_EdgeEnc_Depth_WldSp = NetArchParam[24]
        MLP_Phi_Width_WldSp = NetArchParam[25]
        MLP_Phi_Depth_WldSp = NetArchParam[26]
        MessageDim_WldSp = NetArchParam[27]
        self.NetArchParam = NetArchParam
        self.TrainStats = TrainStats
        self.NumOutputs = NumOutputs
        self.MsgPassRounds = MsgPassRounds
        self.CollisionRadius = CollRadius
        self.encode_nodal = SimpleMLP(
            NodalFeatDim, MLP_NodalEnc_Width, MLP_NodalEnc_Depth, NodalEmbedDim
        )
        self.encode_edge = SimpleMLP(
            EdgeFeatDim, MLP_EdgeEnc_Width, MLP_EdgeEnc_Depth, EdgeEmbedDim
        )
        self.encode_edge_WS = SimpleMLP(
            EdgeFeatDim_WldSp,
            MLP_EdgeEnc_Width_WldSp,
            MLP_EdgeEnc_Depth_WldSp,
            EdgeEmbedDim_WldSp,
        )
        self.encode_graph_level = SimpleMLP(
            GraphFeatDim, MLP_GraphEnc_Width, MLP_GraphEnc_Depth, GraphEmbedDim
        )
        self.processors = torch.nn.ModuleList(
            [
                Processor(
                    NodalEmbedDim,
                    EdgeEmbedDim,
                    EdgeEmbedDim_WldSp,
                    MLP_Phi_Width,
                    MLP_Phi_Depth,
                    MLP_Phi_Width_WldSp,
                    MLP_Phi_Depth_WldSp,
                    MLP_Gamma_Width,
                    MLP_Gamma_Depth,
                    MessageDim,
                    MessageDim_WldSp,
                )
                for i in range(MsgPassRounds)
            ]
        )
        self.decoders = torch.nn.ModuleList(
            [
                SimpleMLP(NodalEmbedDim, MLP_Dec_Width, MLP_Dec_Depth, 1)
                for i in range(NumOutputs)
            ]
        )
        (
            self.TotalParameters,
            self.TotalTrainableParameters,
        ) = self.CountNumberOfTrainableParameters()

    def forward_features(self, x, edge_index, graph_level, edge_index_WS):
        """Return the conditioned node features shared by the prediction heads."""
        disp_ji = x[edge_index[0, :], 0:3] - x[edge_index[1, :], 0:3]
        dist_ji = torch.linalg.vector_norm(disp_ji, ord=2, dim=1, keepdim=True)
        edge_feature_ji = torch.cat((disp_ji, dist_ji), dim=1)
        edge_feature_ij = torch.cat((torch.mul(-1, disp_ji), dist_ji), dim=1)
        disp_ji_WS = x[edge_index_WS[0, :], 0:3] - x[edge_index_WS[1, :], 0:3]
        dist_ji_WS = torch.linalg.vector_norm(disp_ji_WS, ord=2, dim=1, keepdim=True)
        edge_feature_ji_WS = torch.cat((disp_ji_WS, dist_ji_WS), dim=1)
        edge_feature_ij_WS = torch.cat((torch.mul(-1, disp_ji_WS), dist_ji_WS), dim=1)
        x = self.encode_nodal(x)
        edge_feature_ji = self.encode_edge(edge_feature_ji)
        edge_feature_ij = self.encode_edge(edge_feature_ij)
        edge_feature_ji_WS = self.encode_edge_WS(edge_feature_ji_WS)
        edge_feature_ij_WS = self.encode_edge_WS(edge_feature_ij_WS)
        graph_level_enc = self.encode_graph_level(graph_level)
        for MsgPassIteration in range(self.MsgPassRounds):
            (
                x,
                edge_feature_ij,
                edge_feature_ji,
                edge_feature_ij_WS,
                edge_feature_ji_WS,
            ) = self.processors[MsgPassIteration](
                x=x,
                edge_index=edge_index,
                edge_feature_ji=edge_feature_ji,
                edge_feature_ij=edge_feature_ij,
                edge_index_WrldSp=edge_index_WS,
                edge_feature_ji_WrldSp=edge_feature_ji_WS,
                edge_feature_ij_WrldSp=edge_feature_ij_WS,
            )
        return torch.mul(x, graph_level_enc)

    def forward(self, x, edge_index, graph_level, edge_index_WS):
        x = self.forward_features(x, edge_index, graph_level, edge_index_WS)
        return torch.cat((self.decoders[0](x), self.decoders[1](x), self.decoders[2](x)), 1)

    def CountNumberOfTrainableParameters(self):
        TotalParameters = sum((p.numel() for p in self.parameters()))
        TotalTrainableParameters = sum(
            (p.numel() for p in self.parameters() if p.requires_grad)
        )
        return (TotalParameters, TotalTrainableParameters)
