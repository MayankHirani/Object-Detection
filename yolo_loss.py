import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.autograd import Variable


def compute_iou(box1, box2):
    """Compute the intersection over union of two set of boxes, each box is [x1,y1,x2,y2].
    Args:
      box1: (tensor) bounding boxes, sized [N,4].
      box2: (tensor) bounding boxes, sized [M,4].
    Return:
      (tensor) iou, sized [N,M].
    """
    N = box1.size(0)
    M = box2.size(0)

    lt = torch.max(
        box1[:, :2].unsqueeze(1).expand(N, M, 2),  # [N,2] -> [N,1,2] -> [N,M,2]
        box2[:, :2].unsqueeze(0).expand(N, M, 2),  # [M,2] -> [1,M,2] -> [N,M,2]
    )

    rb = torch.min(
        box1[:, 2:].unsqueeze(1).expand(N, M, 2),  # [N,2] -> [N,1,2] -> [N,M,2]
        box2[:, 2:].unsqueeze(0).expand(N, M, 2),  # [M,2] -> [1,M,2] -> [N,M,2]
    )

    wh = rb - lt  # [N,M,2]
    wh[wh < 0] = 0  # clip at 0
    inter = wh[:, :, 0] * wh[:, :, 1]  # [N,M]

    area1 = (box1[:, 2] - box1[:, 0]) * (box1[:, 3] - box1[:, 1])  # [N,]
    area2 = (box2[:, 2] - box2[:, 0]) * (box2[:, 3] - box2[:, 1])  # [M,]
    area1 = area1.unsqueeze(1).expand_as(inter)  # [N,] -> [N,1] -> [N,M]
    area2 = area2.unsqueeze(0).expand_as(inter)  # [M,] -> [1,M] -> [N,M]

    iou = inter / (area1 + area2 - inter)
    return iou


class YoloLoss(nn.Module):
    def __init__(self, S, B, l_coord, l_noobj):
        super(YoloLoss, self).__init__()
        self.S = S
        self.B = B
        self.l_coord = l_coord
        self.l_noobj = l_noobj
        self.device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    def xywh2xyxy(self, boxes):
        """
        Parameters:
        boxes: (N,4) representing by x,y,w,h

        Returns:
        boxes: (N,4) representing by x1,y1,x2,y2

        if for a Box b the coordinates are represented by [x, y, w, h] then
        x1, y1 = x/S - 0.5*w, y/S - 0.5*h ; x2,y2 = x/S + 0.5*w, y/S + 0.5*h
        Note: Over here initially x, y are the center of the box and w,h are width and height.
        """
        ### CODE ###
        new_boxes = torch.zeros_like(boxes)
        new_boxes[:, 0] = boxes[:, 0] / self.S - 0.5 * boxes[:, 2]
        new_boxes[:, 1] = boxes[:, 1] / self.S - 0.5 * boxes[:, 3]
        new_boxes[:, 2] = boxes[:, 0] / self.S + 0.5 * boxes[:, 2]
        new_boxes[:, 3] = boxes[:, 1] / self.S + 0.5 * boxes[:, 3]

        return new_boxes

    def find_best_iou_boxes(self, pred_box_list, box_target):
        """
        Parameters:
        box_pred_list : (list) [tensor() size (-1, 5)]  
        box_target : (tensor)  size (-1, 4)

        Returns:
        best_iou: (tensor) size (-1, 1)
        best_boxes : (tensor) size (-1, 5), containing the boxes which give the best iou among the two (self.B) predictions

        Hints:
        1) Find the iou's of each of the 2 bounding boxes of each grid cell of each image.
        2) For finding iou's use the compute_iou function
        3) use xywh2xyxy to convert bbox format if necessary,
        Note: Over here initially x, y are the center of the box and w,h are width and height.
        We perform this transformation to convert the correct coordinates into bounding box coordinates.
        """

        ### CODE ###
        # https://campuswire.com/c/G88833DE4/feed/509
        # box_target = box_target.detach()
        N = box_target.shape[0] # Number of cells
        pred1 = self.xywh2xyxy(pred_box_list[0][:, :4]) # First Nx4 tensor in the list (first boxes in each cell)
        pred2 = self.xywh2xyxy(pred_box_list[1][:, :4]) # Second Nx4 tensor in the list (second boxes in each cell)
        box_target_bbox = self.xywh2xyxy(box_target)
        iou_boxes1 = torch.diag(compute_iou(pred1, box_target_bbox)) # IOUs between first boxes and targets
        iou_boxes2 = torch.diag(compute_iou(pred2, box_target_bbox)) # IOUs between second boxes and targets
        iou_boxes = torch.stack((iou_boxes1, iou_boxes2)) # 2xN array, top row is first IOUs bottom row is second IOUs
        best_ious, best_boxes_indices = torch.max(iou_boxes, axis=0) # 1xN max IOU for each cell in each column, 
                                                                     # 1xN indices of which box was bigger (0 or 1)
        both = torch.stack((pred_box_list[0], pred_box_list[1])) # 2xNx5 has all boxes
        best_boxes = both[best_boxes_indices, torch.arange(N)] # Use the indices to choose from all boxes and take best ones
        # return best_ious.view(-1, 1).detach(), best_boxes # Makes the object_loss way too high
        return best_ious.detach(), best_boxes

    def get_class_prediction_loss(self, classes_pred, classes_target, has_object_map):
        """
        Parameters:
        classes_pred : (tensor) size (batch_size, S, S, 20)
        classes_target : (tensor) size (batch_size, S, S, 20)
        has_object_map: (tensor) size (batch_size, S, S)

        Returns:
        class_loss : scalar
        """
        ### CODE ###
        # Extract only the predictions that had objects (https://campuswire.com/c/G88833DE4/feed/607)
        classes_pred_objects = classes_pred[has_object_map]
        classes_target_objects = classes_target[has_object_map]
        # Efficient way : Compute the squared differences between predictions and targets and then sum them all
        loss = torch.sum(torch.square(classes_target_objects - classes_pred_objects))
        # Inefficient way : Same thing but for loops
        # loss = 0
        # for img in has_object_map.shape[0]:
        #     for c in range(20):
        #         for x in range(self.S):
        #             for y in range(self.S):
        #                 loss += (classes_target_objects[img][x][y][c] - classes_pred_objects[img][x][y][c])**2
        return loss

    def get_no_object_loss(self, pred_boxes_list, has_object_map):
        """
        Parameters:
        pred_boxes_list: (list) [(tensor) size (N, S, S, 5)  for B pred_boxes]
        has_object_map: (tensor) size (N, S, S)

        Returns:
        loss : scalar

        Hints:
        1) Only compute loss for cell which doesn't contain object
        2) compute loss for all predictions in the pred_boxes_list list
        3) You can assume the ground truth confidence of non-object cells is 0
        """
        ### CODE ###
        # Only use predictions of cells that DONT have objects (use ~ for cool way of inverting bools)
        pred_boxes_list_confidences = [pred_boxes_list[0][:, :, :, 4], pred_boxes_list[1][:, :, :, 4]] # Only use the 5th values, confidence
        pred_boxes_list_no_objects = [pred_boxes_list_confidences[0][~has_object_map], pred_boxes_list_confidences[1][~has_object_map]]
        # Since ground truth confidence is 0, loss for each cell is pred_conf^2
        loss = self.l_noobj * (torch.sum(torch.square(pred_boxes_list_no_objects[0])) \
                             + torch.sum(torch.square(pred_boxes_list_no_objects[1])))
        return loss

    def get_contain_conf_loss(self, box_pred_conf, box_target_conf):
        """
        Parameters:
        box_pred_conf : (tensor) size (-1,1)
        box_target_conf: (tensor) size (-1,1)

        Returns:
        contain_loss : scalar

        Hints:
        The box_target_conf should be treated as ground truth, i.e., no gradient

        """
        ### CODE
        # Question: Why does the target box have confidence?
        loss = torch.sum(torch.square(box_target_conf.detach() - box_pred_conf))
        return loss

    def get_regression_loss(self, box_pred_response, box_target_response):
        """
        Parameters:
        box_pred_response : (tensor) size (-1, 4)
        box_target_response : (tensor) size (-1, 4)
        Note : -1 corresponds to ravels the tensor into the dimension specified
        See : https://pytorch.org/docs/stable/tensors.html#torch.Tensor.view_as

        Returns:
        reg_loss : scalar

        """
        ### CODE
        # box_target_response.detach()
        reg_loss = 0
        # squared differences of x and y from target to pred
        reg_loss += torch.sum(torch.square(box_target_response[:,0] - box_pred_response[:,0]) \
                            + torch.square(box_target_response[:,1] - box_pred_response[:,1]))
        # squared differences of sqrt(w) and sqrt(h) from target to pred
        reg_loss += torch.sum(torch.square(torch.sqrt(box_target_response[:,2]) - torch.sqrt(box_pred_response[:,2])) \
                    + torch.square(torch.sqrt(box_target_response[:,3]) - torch.sqrt(box_pred_response[:,3])))
        return self.l_coord * reg_loss

    def forward(self, pred_tensor, target_boxes, target_cls, has_object_map):
        """
        pred_tensor: (tensor) size(N,S,S,Bx5+20=30) where:  
                            N - batch_size
                            S - width/height of network output grid
                            B - number of bounding boxes this grid cell is a part of = 2
                            5 - number of bounding box values corresponding to [x, y, w, h, c]
                                where x - x_coord, y - y_coord, w - width, h - height, c - confidence of having an object
                            20 - number of classes

        target_boxes: (tensor) size (N, S, S, 4): the ground truth bounding boxes
        target_cls: (tensor) size (N, S, S, 20): the ground truth class
        has_object_map: (tensor, bool) size (N, S, S): the ground truth for whether each cell contains an object (True/False)

        Returns:
        loss_dict (dict): with key value stored for total_loss, reg_loss, containing_obj_loss, no_obj_loss and cls_loss
        """
        # Detach things we don't want to store gradients
        target_boxes = target_boxes.detach()
        target_cls = target_cls.detach()
        has_object_map = has_object_map.detach()

        # Move to CUDA
        pred_tensor.to(self.device)
        target_boxes.to(self.device)
        target_cls.to(self.device)
        has_object_map.to(self.device)

        N = pred_tensor.size(0)
        total_loss = 0.0

        # split the pred tensor from an entity to separate tensors:
        # -- pred_boxes_list: a list containing all bbox prediction (list) [(tensor) size (N, S, S, 5)  for B pred_boxes]
        # -- pred_cls (containing all classification prediction)
        pred_boxes_list = [pred_tensor[:,:,:,:5], pred_tensor[:,:,:,5:10]] # List of tensors for boxes1 and boxes2, each is NxSxSx5
        pred_cls = pred_tensor[:,:,:,10:] # NxSxSx20

        # compute classification loss
        classification_loss = self.get_class_prediction_loss(pred_cls, target_cls, has_object_map) / N

        # compute no-object loss
        no_object_loss = self.get_no_object_loss(pred_boxes_list, has_object_map) / N

        # Re-shape boxes in pred_boxes_list and target_boxes to meet the following desires
        # 1) only keep having-object cells
        # 2) vectorize all dimensions except for the last one for faster computation
        pred_boxes_list_squished = [pred_boxes_list[0][has_object_map], \
                                            pred_boxes_list[1][has_object_map]] # Put into list of -1x5s
        target_boxes_squished = target_boxes[has_object_map] # crush into -1x4

        # find the best boxes among the 2 (or self.B) predicted boxes and the corresponding iou
        # (N*S*S)x1 and (N*S*S)x5
        best_ious, best_boxes = self.find_best_iou_boxes(pred_boxes_list_squished, target_boxes_squished)

        # compute regression loss between the found best bbox and GT bbox for all the cell containing objects
        # regression_loss = (self.get_regression_loss(pred_boxes_list_squished[0], target_boxes_squished) \
        #                  + self.get_regression_loss(pred_boxes_list_squished[1], target_boxes_squished)) / N
        regression_loss = self.get_regression_loss(best_boxes, target_boxes_squished) / N

        # compute contain_object_loss (https://campuswire.com/c/G88833DE4/feed/585)
        contain_object_loss = self.get_contain_conf_loss(best_boxes[:,4], best_ious.detach()) / N

        # compute final loss
        total_loss = classification_loss + no_object_loss + regression_loss + contain_object_loss

        # construct return loss_dict
        # your code for loss_dict here
        loss_dict = dict(
            total_loss=total_loss,
            reg_loss=regression_loss,
            containing_obj_loss=contain_object_loss,
            no_obj_loss=no_object_loss,
            cls_loss=classification_loss,
        )
        return loss_dict
