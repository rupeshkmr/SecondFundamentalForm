#include "MidedgeAverageFormulation.h"
#include "../MeshLib/GeometryDerivatives.h"
#include "../MeshLib/MeshConnectivity.h"
#include <iostream>
#include <random>

static Eigen::Vector<Real, 3> secondFundamentalFormEntries(
    const MeshConnectivity& mesh,
    const Eigen::MatrixXd& curPos,
    int face,
    Eigen::Matrix<Real, 3, 18>* derivative,
    std::vector<Eigen::Matrix<Real, 18, 18> >* hessian)
{
	if (derivative)
		derivative->setZero();
	if (hessian)
	{
		hessian->resize(3);
		for (int i = 0; i < 3; i++)
			(*hessian)[i].setZero();
	}

	Eigen::Vector<Real, 3> II;
	Eigen::Vector<Real, 3> oppNormals[3];
	Eigen::Matrix<Real, 3, 9> dn[3];
	std::vector<Eigen::Matrix<Real, 9, 9> > hn[3];
	Eigen::Matrix<Real, 3, 9> dcn;
	std::vector<Eigen::Matrix<Real, 9, 9> > hcn;
	Eigen::Vector<Real, 3> cNormal = faceNormal(mesh, curPos, face, 0, (derivative || hessian) ? &dcn : NULL, hessian ? &hcn : NULL);

	for (int i = 0; i < 3; i++)
	{
		int oppidx = mesh.vertexOppositeFaceEdge(face, i);
		int edge = mesh.faceEdge(face, i);
		int oppface = mesh.edgeFace(edge, 1 - mesh.faceEdgeOrientation(face, i));
		if (oppface == -1)
		{
			oppNormals[i].setZero();
			dn[i].setZero();
			hn[i].resize(3);
			for (int j = 0; j < 3; j++)
				hn[i][j].setZero();
		}
		else
		{
			int idx = 0;
			for (int j = 0; j < 3; j++)
			{
				if (mesh.faceVertex(oppface, j) == oppidx)
					idx = j;
			}
			oppNormals[i] = faceNormal(mesh, curPos, oppface, idx, (derivative || hessian) ? &dn[i] : NULL, hessian ? &hn[i] : NULL);
		}
	}

	Eigen::Vector<Real, 3> qs[3];
	Eigen::Vector<Real, 3> mvec[3];
	Eigen::Vector<Real, 3> qvec[3];
	Real mnorms[3];
	for (int i = 0; i < 3; i++)
	{
		qs[i] = curPos.row(mesh.faceVertex(face, i)).transpose();
		mvec[i] = oppNormals[i] + cNormal;
		mnorms[i] = mvec[i].norm();
	}
	for (int i = 0; i < 3; i++)
	{
		int ip1 = (i + 1) % 3;
		int ip2 = (i + 2) % 3;
		qvec[i] = qs[ip1] + qs[ip2] - 2.0 * qs[i];
	}

	for (int i = 0; i < 3; i++)
	{
		int ip1 = (i + 1) % 3;
		int ip2 = (i + 2) % 3;
		II[i] = (qs[ip1] + qs[ip2] - 2.0 * qs[i]).dot(oppNormals[i]) / mnorms[i];
		if (derivative)
		{
			derivative->block<1, 3>(i, 3 * i) += -2.0 * oppNormals[i].transpose() / mnorms[i];
			derivative->block<1, 3>(i, 3 * ip1) += 1.0 * oppNormals[i].transpose() / mnorms[i];
			derivative->block<1, 3>(i, 3 * ip2) += 1.0 * oppNormals[i].transpose() / mnorms[i];

			derivative->block<1, 3>(i, 9 + 3 * i) += qvec[i].transpose() / mnorms[i] * dn[i].block<3, 3>(0, 0);
			derivative->block<1, 3>(i, 3 * ip2) += qvec[i].transpose() / mnorms[i] * dn[i].block<3, 3>(0, 3);
			derivative->block<1, 3>(i, 3 * ip1) += qvec[i].transpose() / mnorms[i] * dn[i].block<3, 3>(0, 6);

			derivative->block<1, 3>(i, 9 + 3 * i) += -qvec[i].dot(oppNormals[i]) / mnorms[i] / mnorms[i] / mnorms[i] * mvec[i].transpose() * dn[i].block<3, 3>(0, 0);
			derivative->block<1, 3>(i, 3 * ip2) += -qvec[i].dot(oppNormals[i]) / mnorms[i] / mnorms[i] / mnorms[i] * mvec[i].transpose() * dn[i].block<3, 3>(0, 3);
			derivative->block<1, 3>(i, 3 * ip1) += -qvec[i].dot(oppNormals[i]) / mnorms[i] / mnorms[i] / mnorms[i] * mvec[i].transpose() * dn[i].block<3, 3>(0, 6);

			derivative->block<1, 3>(i, 0) += -qvec[i].dot(oppNormals[i]) / mnorms[i] / mnorms[i] / mnorms[i] * mvec[i].transpose() * dcn.block<3, 3>(0, 0);
			derivative->block<1, 3>(i, 3) += -qvec[i].dot(oppNormals[i]) / mnorms[i] / mnorms[i] / mnorms[i] * mvec[i].transpose() * dcn.block<3, 3>(0, 3);
			derivative->block<1, 3>(i, 6) += -qvec[i].dot(oppNormals[i]) / mnorms[i] / mnorms[i] / mnorms[i] * mvec[i].transpose() * dcn.block<3, 3>(0, 6);
		}
		if (hessian)
		{
			int ip1 = (i + 1) % 3;
			int ip2 = (i + 2) % 3;

			int miidx[3];
			miidx[0] = 9 + 3 * i;
			miidx[1] = 3 * ip2;
			miidx[2] = 3 * ip1;

			Eigen::Matrix<Real, 3, 3> dnij[3];
			for (int j = 0; j < 3; j++)
				dnij[j] = dn[i].block<3, 3>(0, 3 * j);

			for (int j = 0; j < 3; j++)
			{

				(*hessian)[i].block<3, 3>(miidx[j], 3 * ip1) += (1.0 / mnorms[i]) * dnij[j].transpose();
				(*hessian)[i].block<3, 3>(miidx[j], 3 * ip2) += (1.0 / mnorms[i]) * dnij[j].transpose();
				(*hessian)[i].block<3, 3>(miidx[j], 3 * i) += (-2.0 / mnorms[i]) * dnij[j].transpose();

				Eigen::Vector<Real, 3> dnijTm = dnij[j].transpose() * mvec[i];
				Eigen::Vector<Real, 3> dcnjTm = (dcn.block<3, 3>(0, 3 * j).transpose() * mvec[i]);
				Eigen::Matrix<Real, 3, 3> term3 = dnijTm * oppNormals[i].transpose();

				(*hessian)[i].block<3, 3>(miidx[j], 3 * ip1) += (-1.0 / mnorms[i] / mnorms[i] / mnorms[i]) * term3;
				(*hessian)[i].block<3, 3>(miidx[j], 3 * ip2) += (-1.0 / mnorms[i] / mnorms[i] / mnorms[i]) * term3;
				(*hessian)[i].block<3, 3>(miidx[j], 3 * i) += (2.0 / mnorms[i] / mnorms[i] / mnorms[i]) * term3;

				Eigen::Matrix<Real, 3, 3> term4 = dcnjTm * oppNormals[i].transpose();

				(*hessian)[i].block<3, 3>(3 * j, 3 * ip1) += (-1.0 / mnorms[i] / mnorms[i] / mnorms[i]) * term4;
				(*hessian)[i].block<3, 3>(3 * j, 3 * ip2) += (-1.0 / mnorms[i] / mnorms[i] / mnorms[i]) * term4;
				(*hessian)[i].block<3, 3>(3 * j, 3 * i) += (2.0 / mnorms[i] / mnorms[i] / mnorms[i]) * term4;

				(*hessian)[i].block<3, 3>(3 * ip1, miidx[j]) += (1.0 / mnorms[i]) * dnij[j];
				(*hessian)[i].block<3, 3>(3 * ip2, miidx[j]) += (1.0 / mnorms[i]) * dnij[j];
				(*hessian)[i].block<3, 3>(3 * i, miidx[j]) += (-2.0 / mnorms[i]) * dnij[j];

				for (int k = 0; k < 3; k++)
				{
					(*hessian)[i].block<3, 3>(miidx[j], miidx[k]) += (-1.0 / mnorms[i] / mnorms[i] / mnorms[i]) * (dnij[j].transpose() * mvec[i]) * (qvec[i].transpose() * dnij[k]);
					(*hessian)[i].block<3, 3>(3 * j, miidx[k]) += (-1.0 / mnorms[i] / mnorms[i] / mnorms[i]) * (dcn.block<3, 3>(0, 3 * j).transpose() * mvec[i]) * (qvec[i].transpose() * dnij[k]);
				}

				Eigen::Matrix<Real, 3, 3> term1 = oppNormals[i] * dnijTm.transpose();
				(*hessian)[i].block<3, 3>(3 * ip1, miidx[j]) += (-1.0 / mnorms[i] / mnorms[i] / mnorms[i]) * term1;
				(*hessian)[i].block<3, 3>(3 * ip2, miidx[j]) += (-1.0 / mnorms[i] / mnorms[i] / mnorms[i]) * term1;
				(*hessian)[i].block<3, 3>(3 * i, miidx[j]) += (2.0 / mnorms[i] / mnorms[i] / mnorms[i]) * term1;

				Eigen::Matrix<Real, 3, 3> term2 = oppNormals[i] * dcnjTm.transpose();
				(*hessian)[i].block<3, 3>(3 * ip1, 3 * j) += (-1.0 / mnorms[i] / mnorms[i] / mnorms[i]) * term2;
				(*hessian)[i].block<3, 3>(3 * ip2, 3 * j) += (-1.0 / mnorms[i] / mnorms[i] / mnorms[i]) * term2;
				(*hessian)[i].block<3, 3>(3 * i, 3 * j) += (2.0 / mnorms[i] / mnorms[i] / mnorms[i]) * term2;

				Eigen::Vector<Real, 3> dnijTq = dnij[j].transpose() * qvec[i];

				for (int k = 0; k < 3; k++)
				{
					(*hessian)[i].block<3, 3>(miidx[j], miidx[k]) += (-1.0 / mnorms[i] / mnorms[i] / mnorms[i]) * dnijTq * (mvec[i].transpose() * dnij[k]);
					(*hessian)[i].block<3, 3>(miidx[j], 3 * k) += (-1.0 / mnorms[i] / mnorms[i] / mnorms[i]) * dnijTq * (mvec[i].transpose() * dcn.block<3, 3>(0, 3 * k));
				}

				Real qdoto = qvec[i].dot(oppNormals[i]);

				for (int k = 0; k < 3; k++)
				{
					(*hessian)[i].block<3, 3>(miidx[j], miidx[k]) += (-1.0 / mnorms[i] / mnorms[i] / mnorms[i]) * qdoto * dnij[j].transpose() * dnij[k];
					(*hessian)[i].block<3, 3>(miidx[j], 3 * k) += (-1.0 / mnorms[i] / mnorms[i] / mnorms[i]) * qdoto * dnij[j].transpose() * dcn.block<3, 3>(0, 3 * k);
					(*hessian)[i].block<3, 3>(3 * j, miidx[k]) += (-1.0 / mnorms[i] / mnorms[i] / mnorms[i]) * qdoto * dcn.block<3, 3>(0, 3 * j).transpose() * dnij[k];
					(*hessian)[i].block<3, 3>(3 * j, 3 * k) += (-1.0 / mnorms[i] / mnorms[i] / mnorms[i]) * qdoto * dcn.block<3, 3>(0, 3 * j).transpose() * dcn.block<3, 3>(0, 3 * k);

					(*hessian)[i].block<3, 3>(miidx[j], miidx[k]) += (3.0 / mnorms[i] / mnorms[i] / mnorms[i] / mnorms[i] / mnorms[i]) * qdoto * dnijTm * (mvec[i].transpose() * dnij[k]);
					(*hessian)[i].block<3, 3>(miidx[j], 3 * k) += (3.0 / mnorms[i] / mnorms[i] / mnorms[i] / mnorms[i] / mnorms[i]) * qdoto * dnijTm * (mvec[i].transpose() * dcn.block<3, 3>(0, 3 * k));
					(*hessian)[i].block<3, 3>(3 * j, miidx[k]) += (3.0 / mnorms[i] / mnorms[i] / mnorms[i] / mnorms[i] / mnorms[i]) * qdoto * dcnjTm * (mvec[i].transpose() * dnij[k]);
					(*hessian)[i].block<3, 3>(3 * j, 3 * k) += (3.0 / mnorms[i] / mnorms[i] / mnorms[i] / mnorms[i] / mnorms[i]) * qdoto * dcnjTm * (mvec[i].transpose() * dcn.block<3, 3>(0, 3 * k));

					for (int l = 0; l < 3; l++)
					{
						(*hessian)[i].block<3, 3>(miidx[j], miidx[k]) += (-1.0 / mnorms[i] / mnorms[i] / mnorms[i]) * qdoto * mvec[i][l] * hn[i][l].block<3, 3>(3 * j, 3 * k);
						(*hessian)[i].block<3, 3>(3 * j, 3 * k) += (-1.0 / mnorms[i] / mnorms[i] / mnorms[i]) * qdoto * mvec[i][l] * hcn[l].block<3, 3>(3 * j, 3 * k);
						(*hessian)[i].block<3, 3>(miidx[j], miidx[k]) += (1.0 / mnorms[i]) * qvec[i][l] * hn[i][l].block<3, 3>(3 * j, 3 * k);
					}
				}
			}
		}
	}

	return II;
}

Eigen::Matrix2d MidedgeAverageFormulation::secondFundamentalForm(
    const MeshConnectivity& mesh,
    const Eigen::MatrixXd& curPos,
    const Eigen::VectorXd& extraDOFs,
    int face,
    Eigen::MatrixXd* derivative,
    std::vector<Eigen::MatrixXd>* hessian) const
{
	if (derivative)
	{
		derivative->resize(4, 18);
		derivative->setZero();
	}
	if (hessian)
	{
		hessian->resize(4);
		for (int i = 0; i < 4; i++)
		{
			(*hessian)[i].resize(18, 18);
			(*hessian)[i].setZero();
		}
	}

	Eigen::Matrix<Real, 3, 18> IIderiv;
	std::vector<Eigen::Matrix<Real, 18, 18> > IIhess;

	Eigen::Vector<Real, 3> II = secondFundamentalFormEntries(mesh, curPos, face, derivative ? &IIderiv : NULL, hessian ? &IIhess : NULL);

	Eigen::Matrix2d result;
	result << II[0] + II[1], II[0], II[0], II[0] + II[2];

	if (derivative)
	{
		derivative->row(0) += IIderiv.row(0);
		derivative->row(0) += IIderiv.row(1);

		derivative->row(1) += IIderiv.row(0);
		derivative->row(2) += IIderiv.row(0);

		derivative->row(3) += IIderiv.row(0);
		derivative->row(3) += IIderiv.row(2);
	}
	if (hessian)
	{
		(*hessian)[0] += IIhess[0];
		(*hessian)[0] += IIhess[1];

		(*hessian)[1] += IIhess[0];
		(*hessian)[2] += IIhess[0];

		(*hessian)[3] += IIhess[0];
		(*hessian)[3] += IIhess[2];
	}

	return result;
}
static Eigen::Vector<Real, 3> secondFundamentalFormEntriesNew(
    const MeshConnectivity& mesh,
    const Eigen::Matrix<Real, 3, Eigen::Dynamic>& curPos,
    int face,
    Eigen::Matrix<Real, 3, 18>* derivative,
    std::array<Eigen::Matrix<Real, 18, 18>, 3>* hessian)
{
	if (derivative)
		derivative->setZero();
	if (hessian)
	{
		for (int i = 0; i < 3; i++)
			(*hessian)[i].setZero();
	}

	Eigen::Vector<Real, 3> II;
	Eigen::Matrix<Real, 3, 9> dcn;
	std::array<Eigen::Matrix<Real, 9, 9>, 3> hcn;
	Eigen::Vector<Real, 3> cNormal = faceNormalNew(mesh, curPos, face, 0, (derivative || hessian) ? &dcn : NULL, hessian ? &hcn : NULL);
	Eigen::Vector<Real, 3> oppNormals[3];
	Eigen::Matrix<Real, 3, 9> dn[3];
	std::array<std::array<Eigen::Matrix<Real, 9, 9>, 3>, 3> hn;

	for (int i = 0; i < 3; i++)
	{
		int oppidx = mesh.vertexOppositeFaceEdge(face, i);
		int edge = mesh.faceEdge(face, i);
		int oppface = mesh.edgeFace(edge, 1 - mesh.faceEdgeOrientation(face, i));
		if (oppface == -1)
		{
			oppNormals[i].setZero();
			dn[i].setZero();
			for (int j = 0; j < 3; j++)
				hn[i][j].setZero();
		}
		else
		{
			int idx = 0;
			for (int j = 0; j < 3; j++)
			{
				if (mesh.faceVertex(oppface, j) == oppidx)
					idx = j;
			}
			oppNormals[i] = faceNormalNew(mesh, curPos, oppface, idx, (derivative || hessian) ? &dn[i] : NULL, hessian ? &hn[i] : NULL);
		}
	}

	Eigen::Vector<Real, 3> qs[3];
	Eigen::Vector<Real, 3> mvec[3];
	Eigen::Vector<Real, 3> qvec[3];
	Real mnorms[3];
	for (int i = 0; i < 3; i++)
	{
		qs[i] = curPos.col(mesh.faceVertex(face, i)).transpose();
		mvec[i] = oppNormals[i] + cNormal;
		mnorms[i] = mvec[i].norm();
	}
	for (int i = 0; i < 3; i++)
	{
		int ip1 = (i + 1) % 3;
		int ip2 = (i + 2) % 3;
		qvec[i] = qs[ip1] + qs[ip2] - 2.0 * qs[i];
	}

	for (int i = 0; i < 3; i++)
	{
		int ip1 = (i + 1) % 3;
		int ip2 = (i + 2) % 3;
		II[i] = (qs[ip1] + qs[ip2] - 2.0 * qs[i]).dot(oppNormals[i]) / mnorms[i];
		if (derivative)
		{
			derivative->block<1, 3>(i, 3 * i).noalias() += -2.0 * oppNormals[i].transpose() / mnorms[i];
			derivative->block<1, 3>(i, 3 * ip1).noalias() += 1.0 * oppNormals[i].transpose() / mnorms[i];
			derivative->block<1, 3>(i, 3 * ip2).noalias() += 1.0 * oppNormals[i].transpose() / mnorms[i];
			Eigen::Vector<Real, 9> tvec = qvec[i].transpose() * dn[i].block<3, 9>(0, 0) / mnorms[i];
			// TODO: check why it gives finite error
			derivative->block<1, 3>(i, 9 + 3 * i).noalias() += tvec.segment<3>(0);
			derivative->block<1, 3>(i, 3 * ip2).noalias() += tvec.segment<3>(3);
			derivative->block<1, 3>(i, 3 * ip1).noalias() += tvec.segment<3>(6);

			// derivative->block<1, 3>(i, 9 + 3 * i) += qvec[i].transpose() / mnorms[i] * dn[i].block<3, 3>(0, 0);
			// derivative->block<1, 3>(i, 3 * ip2) += qvec[i].transpose() / mnorms[i] * dn[i].block<3, 3>(0, 3);
			// derivative->block<1, 3>(i, 3 * ip1) += qvec[i].transpose() / mnorms[i] * dn[i].block<3, 3>(0, 6);

			tvec = -qvec[i].dot(oppNormals[i]) / mnorms[i] / mnorms[i] / mnorms[i] * mvec[i].transpose() * dn[i].block<3, 9>(0, 0);

			derivative->block<1, 3>(i, 9 + 3 * i).noalias() += tvec.segment<3>(0);
			derivative->block<1, 3>(i, 3 * ip2).noalias() += tvec.segment<3>(3);
			derivative->block<1, 3>(i, 3 * ip1).noalias() += tvec.segment<3>(6);
			// derivative->block<1, 3>(i, 9 + 3 * i) += -qvec[i].dot(oppNormals[i]) / mnorms[i] / mnorms[i] / mnorms[i] * mvec[i].transpose() * dn[i].block<3, 3>(0, 0);
			// derivative->block<1, 3>(i, 3 * ip2) += -qvec[i].dot(oppNormals[i]) / mnorms[i] / mnorms[i] / mnorms[i] * mvec[i].transpose() * dn[i].block<3, 3>(0, 3);
			// derivative->block<1, 3>(i, 3 * ip1) += -qvec[i].dot(oppNormals[i]) / mnorms[i] / mnorms[i] / mnorms[i] * mvec[i].transpose() * dn[i].block<3, 3>(0, 6);
			tvec = -qvec[i].dot(oppNormals[i]) / mnorms[i] / mnorms[i] / mnorms[i] * mvec[i].transpose() * dcn.block<3, 9>(0, 0);

			derivative->block<1, 3>(i, 0).noalias() += tvec.segment<3>(0);
			derivative->block<1, 3>(i, 3).noalias() += tvec.segment<3>(3);
			derivative->block<1, 3>(i, 6).noalias() += tvec.segment<3>(6);
			// derivative->block<1, 3>(i, 0) += -qvec[i].dot(oppNormals[i]) / mnorms[i] / mnorms[i] / mnorms[i] * mvec[i].transpose() * dcn.block<3, 3>(0, 0);
			// derivative->block<1, 3>(i, 3) += -qvec[i].dot(oppNormals[i]) / mnorms[i] / mnorms[i] / mnorms[i] * mvec[i].transpose() * dcn.block<3, 3>(0, 3);
			// derivative->block<1, 3>(i, 6) += -qvec[i].dot(oppNormals[i]) / mnorms[i] / mnorms[i] / mnorms[i] * mvec[i].transpose() * dcn.block<3, 3>(0, 6);
		}
		if (hessian)
		{
			int ip1 = (i + 1) % 3;
			int ip2 = (i + 2) % 3;

			int miidx[3];
			miidx[0] = 9 + 3 * i;
			miidx[1] = 3 * ip2;
			miidx[2] = 3 * ip1;

			Eigen::Matrix<Real, 3, 3> dnij[3];
			for (int j = 0; j < 3; j++)
				dnij[j] = dn[i].block<3, 3>(0, 3 * j);

			for (int j = 0; j < 3; j++)
			{

				(*hessian)[i].block<3, 3>(miidx[j], 3 * ip1).noalias() += (1.0 / mnorms[i]) * dn[i].block<3, 3>(0, 3 * j).transpose();
				(*hessian)[i].block<3, 3>(miidx[j], 3 * ip2).noalias() += (1.0 / mnorms[i]) * dn[i].block<3, 3>(0, 3 * j).transpose();
				(*hessian)[i].block<3, 3>(miidx[j], 3 * i).noalias() += (-2.0 / mnorms[i]) * dn[i].block<3, 3>(0, 3 * j).transpose();

				// (*hessian)[i].block<3, 3>(miidx[j], 3 * ip1) += (1.0 / mnorms[i]) * dnij[j].transpose();
				// (*hessian)[i].block<3, 3>(miidx[j], 3 * ip2) += (1.0 / mnorms[i]) * dnij[j].transpose();
				// (*hessian)[i].block<3, 3>(miidx[j], 3 * i) += (-2.0 / mnorms[i]) * dnij[j].transpose();

				Eigen::Vector<Real, 3> dnijTm = dn[i].block<3, 3>(0, 3 * j).transpose() * mvec[i];
				// Eigen::Vector<Real, 3> dnijTm = dnij[j].transpose() * mvec[i];
				Eigen::Vector<Real, 3> dcnjTm = (dcn.block<3, 3>(0, 3 * j).transpose() * mvec[i]);
				Eigen::Matrix<Real, 3, 3> term3 = dnijTm * oppNormals[i].transpose();

				(*hessian)[i].block<3, 3>(miidx[j], 3 * ip1).noalias() += (-1.0 / mnorms[i] / mnorms[i] / mnorms[i]) * term3;
				(*hessian)[i].block<3, 3>(miidx[j], 3 * ip2).noalias() += (-1.0 / mnorms[i] / mnorms[i] / mnorms[i]) * term3;
				(*hessian)[i].block<3, 3>(miidx[j], 3 * i).noalias() += (2.0 / mnorms[i] / mnorms[i] / mnorms[i]) * term3;

				Eigen::Matrix<Real, 3, 3> term4 = dcnjTm * oppNormals[i].transpose();

				(*hessian)[i].block<3, 3>(3 * j, 3 * ip1).noalias() += (-1.0 / mnorms[i] / mnorms[i] / mnorms[i]) * term4;
				(*hessian)[i].block<3, 3>(3 * j, 3 * ip2).noalias() += (-1.0 / mnorms[i] / mnorms[i] / mnorms[i]) * term4;
				(*hessian)[i].block<3, 3>(3 * j, 3 * i).noalias() += (2.0 / mnorms[i] / mnorms[i] / mnorms[i]) * term4;
				auto&& dnijslice = dn[i].block<3, 3>(0, 3 * j);
				(*hessian)[i].block<3, 3>(3 * ip1, miidx[j]).noalias() += (1.0 / mnorms[i]) * dn[i].block<3, 3>(0, 3 * j);
				(*hessian)[i].block<3, 3>(3 * ip2, miidx[j]).noalias() += (1.0 / mnorms[i]) * dnijslice;
				(*hessian)[i].block<3, 3>(3 * i, miidx[j]).noalias() += (-2.0 / mnorms[i]) * dnijslice;
				// TODO: Vectorize
				// for (int k = 0; k < 3; k++)
				// {
				// 	(*hessian)[i].block<3, 3>(miidx[j], miidx[k]) += (-1.0 / mnorms[i] / mnorms[i] / mnorms[i]) * (dnij[j].transpose() * mvec[i]) * (qvec[i].transpose() * dnij[k]);
				// 	(*hessian)[i].block<3, 3>(3 * j, miidx[k]) += (-1.0 / mnorms[i] / mnorms[i] / mnorms[i]) * (dcn.block<3, 3>(0, 3 * j).transpose() * mvec[i]) * (qvec[i].transpose() * dnij[k]);
				// }
				Eigen::Matrix<Real, 3, 9> tvec = (-1.0 / mnorms[i] / mnorms[i] / mnorms[i]) * mvec[i] * qvec[i].transpose() * dn[i].block<3, 9>(0, 0);
				Eigen::Matrix<Real, 3, 9> tmat1 = dn[i].block<3, 3>(0, 3 * j).transpose() * tvec;
				(*hessian)[i].block<3, 3>(miidx[j], miidx[0]).noalias() += tmat1.block<3, 3>(0, 0);

				(*hessian)[i].block<3, 3>(miidx[j], miidx[1]).noalias() += tmat1.block<3, 3>(0, 3);

				(*hessian)[i].block<3, 3>(miidx[j], miidx[2]).noalias() += tmat1.block<3, 3>(0, 6);

				tmat1.noalias() = dcn.block<3, 3>(0, 3 * j).transpose() * tvec;
				(*hessian)[i].block<3, 3>(3 * j, miidx[1]).noalias() += tmat1.block<3, 3>(0, 3);
				(*hessian)[i].block<3, 3>(3 * j, miidx[0]).noalias() += tmat1.block<3, 3>(0, 0);
				(*hessian)[i].block<3, 3>(3 * j, miidx[2]).noalias() += tmat1.block<3, 3>(0, 6);
				// (*hessian)[i].block<3, 3>(miidx[j], miidx[1]).noalias() += (-1.0 / mnorms[i] / mnorms[i] / mnorms[i]) * (dn[i].block<3, 3>(0, 3 * j).transpose() * mvec[i]) * tvec.block<1, 3>(0, 3);
				// (*hessian)[i].block<3, 3>(3 * j, miidx[1]).noalias() += (-1.0 / mnorms[i] / mnorms[i] / mnorms[i]) * (dcn.block<3, 3>(0, 3 * j).transpose() * mvec[i]) * tvec.block<1, 3>(0, 3);
				//
				// (*hessian)[i].block<3, 3>(miidx[j], miidx[2]).noalias() += (-1.0 / mnorms[i] / mnorms[i] / mnorms[i]) * (dn[i].block<3, 3>(0, 3 * j).transpose() * mvec[i]) * tvec.block<1, 3>(0, 6);
				// (*hessian)[i].block<3, 3>(3 * j, miidx[2]).noalias() += (-1.0 / mnorms[i] / mnorms[i] / mnorms[i]) * (dcn.block<3, 3>(0, 3 * j).transpose() * mvec[i]) * tvec.block<1, 3>(0, 6);

				Eigen::Matrix<Real, 3, 3> term1 = oppNormals[i] * dnijTm.transpose();
				(*hessian)[i].block<3, 3>(3 * ip1, miidx[j]).noalias() += (-1.0 / mnorms[i] / mnorms[i] / mnorms[i]) * term1;
				(*hessian)[i].block<3, 3>(3 * ip2, miidx[j]).noalias() += (-1.0 / mnorms[i] / mnorms[i] / mnorms[i]) * term1;
				(*hessian)[i].block<3, 3>(3 * i, miidx[j]).noalias() += (2.0 / mnorms[i] / mnorms[i] / mnorms[i]) * term1;

				Eigen::Matrix<Real, 3, 3> term2 = oppNormals[i] * dcnjTm.transpose();
				(*hessian)[i].block<3, 3>(3 * ip1, 3 * j).noalias() += (-1.0 / mnorms[i] / mnorms[i] / mnorms[i]) * term2;
				(*hessian)[i].block<3, 3>(3 * ip2, 3 * j).noalias() += (-1.0 / mnorms[i] / mnorms[i] / mnorms[i]) * term2;
				(*hessian)[i].block<3, 3>(3 * i, 3 * j).noalias() += (2.0 / mnorms[i] / mnorms[i] / mnorms[i]) * term2;

				Eigen::Vector<Real, 3> dnijTq = dnijslice.transpose() * qvec[i];
				Eigen::Matrix<Real, 3, 3> tvec2 = (-1.0 / mnorms[i] / mnorms[i] / mnorms[i]) * dn[i].block<3, 3>(0, 3 * j).transpose() * qvec[i] * mvec[i].transpose();
				tmat1.noalias() = tvec2 * dn[i].block<3, 9>(0, 0);
				(*hessian)[i].block<3, 3>(miidx[j], miidx[0]).noalias() += tmat1.block<3, 3>(0, 0);
				(*hessian)[i].block<3, 3>(miidx[j], miidx[1]).noalias() += tmat1.block<3, 3>(0, 3);
				(*hessian)[i].block<3, 3>(miidx[j], miidx[2]).noalias() += tmat1.block<3, 3>(0, 6);

				tmat1.noalias() = tvec2 * dcn;
				(*hessian)[i].block<3, 3>(miidx[j], 3 * 0).noalias() += tmat1.block<3, 3>(0, 3 * 0);
				(*hessian)[i].block<3, 3>(miidx[j], 3 * 1).noalias() += tmat1.block<3, 3>(0, 3 * 1);
				(*hessian)[i].block<3, 3>(miidx[j], 3 * 2).noalias() += tmat1.block<3, 3>(0, 3 * 2);

				// (*hessian)[i].block<3, 3>(miidx[j], miidx[0]).noalias() += (-1.0 / mnorms[i] / mnorms[i] / mnorms[i]) * dnijTq * (mvec[i].transpose() * dn[i].block<3, 3>(0, 0));
				// (*hessian)[i].block<3, 3>(miidx[j], 3 * 0).noalias() += (-1.0 / mnorms[i] / mnorms[i] / mnorms[i]) * dnijTq * (mvec[i].transpose() * dcn.block<3, 3>(0, 3 * 0));
				//
				// (*hessian)[i].block<3, 3>(miidx[j], miidx[1]).noalias() += (-1.0 / mnorms[i] / mnorms[i] / mnorms[i]) * dnijTq * (mvec[i].transpose() * dn[i].block<3, 3>(0, 3));
				// (*hessian)[i].block<3, 3>(miidx[j], 3 * 1).noalias() += (-1.0 / mnorms[i] / mnorms[i] / mnorms[i]) * dnijTq * (mvec[i].transpose() * dcn.block<3, 3>(0, 3 * 1));
				//
				// (*hessian)[i].block<3, 3>(miidx[j], miidx[2]).noalias() += (-1.0 / mnorms[i] / mnorms[i] / mnorms[i]) * dnijTq * (mvec[i].transpose() * dnij[2]);
				// (*hessian)[i].block<3, 3>(miidx[j], 3 * 2).noalias() += (-1.0 / mnorms[i] / mnorms[i] / mnorms[i]) * dnijTq * (mvec[i].transpose() * dcn.block<3, 3>(0, 3 * 2));
				// for (int k = 0; k < 3; k++)
				// {
				// 	(*hessian)[i].block<3, 3>(miidx[j], miidx[k]).noalias() += (-1.0 / mnorms[i] / mnorms[i] / mnorms[i]) * dnijTq * (mvec[i].transpose() * dnij[k]);
				// 	(*hessian)[i].block<3, 3>(miidx[j], 3 * k).noalias() += (-1.0 / mnorms[i] / mnorms[i] / mnorms[i]) * dnijTq * (mvec[i].transpose() * dcn.block<3, 3>(0, 3 * k));
				// }

				Real qdoto = qvec[i].dot(oppNormals[i]);
				tmat1.noalias() = (-1.0 / mnorms[i] / mnorms[i] / mnorms[i]) * qdoto * dn[i].block<3, 3>(0, 3 * j).transpose() * dn[i].block<3, 9>(0, 0);
				Eigen::Matrix<Real, 3, 9> tmat2 = (-1.0 / mnorms[i] / mnorms[i] / mnorms[i]) * qdoto * dcn.block<3, 3>(0, 3 * j).transpose() * dn[i].block<3, 9>(0, 0);

				(*hessian)[i].block<3, 9>(miidx[j], 0).noalias() += (-1.0 / mnorms[i] / mnorms[i] / mnorms[i]) * qdoto * dn[i].block<3, 3>(0, 3 * j).transpose() * dcn.block<3, 9>(0, 0);
				(*hessian)[i].block<3, 9>(3 * j, 0).noalias() += (-1.0 / mnorms[i] / mnorms[i] / mnorms[i]) * qdoto * dcn.block<3, 3>(0, 3 * j).transpose() * dcn.block<3, 9>(0, 0);

				(*hessian)[i].block<3, 9>(miidx[j], 0).noalias() += (3.0 / mnorms[i] / mnorms[i] / mnorms[i] / mnorms[i] / mnorms[i]) * qdoto * dnijTm * (mvec[i].transpose() * dcn.block<3, 9>(0, 0));
				(*hessian)[i].block<3, 9>(3 * j, 0).noalias() += (3.0 / mnorms[i] / mnorms[i] / mnorms[i] / mnorms[i] / mnorms[i]) * qdoto * dcnjTm * (mvec[i].transpose() * dcn.block<3, 9>(0, 0));
				Eigen::Matrix<Real, 3, 9> tmat3 = (3.0 / mnorms[i] / mnorms[i] / mnorms[i] / mnorms[i] / mnorms[i]) * qdoto * dcnjTm * (mvec[i].transpose() * dn[i]);
				Eigen::Matrix<Real, 3, 9> tmat4 = (3.0 / mnorms[i] / mnorms[i] / mnorms[i] / mnorms[i] / mnorms[i]) * qdoto * dnijTm * (mvec[i].transpose() * dn[i]);
				for (int k = 0; k < 3; k++)
				{
					(*hessian)[i].block<3, 3>(miidx[j], miidx[k]).noalias() += tmat1.block<3, 3>(0, 3 * k);
					(*hessian)[i].block<3, 3>(3 * j, miidx[k]).noalias() += tmat2.block<3, 3>(0, 3 * k);
					// (*hessian)[i].block<3, 3>(miidx[j], 3 * k).noalias() += (3.0 / mnorms[i] / mnorms[i] / mnorms[i] / mnorms[i] / mnorms[i]) * qdoto * dnijTm * (mvec[i].transpose() * dcn.block<3, 3>(0, 3 * k));
					// (*hessian)[i].block<3, 3>(3 * j, 3 * k).noalias() += (3.0 / mnorms[i] / mnorms[i] / mnorms[i] / mnorms[i] / mnorms[i]) * qdoto * dcnjTm * (mvec[i].transpose() * dcn.block<3, 3>(0, 3 * k));
					(*hessian)[i].block<3, 3>(3 * j, miidx[k]).noalias() += tmat3.block<3, 3>(0, 3 * k);
					(*hessian)[i].block<3, 3>(miidx[j], miidx[k]).noalias() += tmat4.block<3, 3>(0, 3 * k);

					for (int l = 0; l < 3; l++)
					{
						(*hessian)[i].block<3, 3>(miidx[j], miidx[k]).noalias() += (-1.0 / mnorms[i] / mnorms[i] / mnorms[i]) * qdoto * mvec[i][l] * hn[i][l].block<3, 3>(3 * j, 3 * k);
						(*hessian)[i].block<3, 3>(3 * j, 3 * k).noalias() += (-1.0 / mnorms[i] / mnorms[i] / mnorms[i]) * qdoto * mvec[i][l] * hcn[l].block<3, 3>(3 * j, 3 * k);
						(*hessian)[i].block<3, 3>(miidx[j], miidx[k]).noalias() += (1.0 / mnorms[i]) * qvec[i][l] * hn[i][l].block<3, 3>(3 * j, 3 * k);
					}
				}
			}
		}
	}
	return II;
}
Eigen::Matrix2d MidedgeAverageFormulation::secondFundamentalFormNew(
    const MeshConnectivity& mesh,
    const Eigen::Matrix<Real, 3, Eigen::Dynamic>& curPos,
    const Eigen::VectorXd& extraDOFs,
    int face,
    Eigen::Matrix<Real, 4, 18>* derivative,
    std::array<Eigen::Matrix<Real, 18, 18>, 4>* hessian) const
{
	if (derivative)
	{
		derivative->setZero();
	}
	if (hessian)
	{
		for (int i = 0; i < 4; i++)
		{
			(*hessian)[i].setZero();
		}
	}

	Eigen::Matrix<Real, 3, 18> IIderiv;
	std::array<Eigen::Matrix<Real, 18, 18>, 3> IIhess;

	Eigen::Vector<Real, 3> II = secondFundamentalFormEntriesNew(mesh, curPos, face, derivative ? &IIderiv : NULL, hessian ? &IIhess : NULL);

	Eigen::Matrix<Real, 2, 2> result;
	result << II[0] + II[1], II[0], II[0], II[0] + II[2];

	if (derivative)
	{
		derivative->row(0) += IIderiv.row(0);
		derivative->row(0) += IIderiv.row(1);
		derivative->row(1) += IIderiv.row(0);
		derivative->row(2) += IIderiv.row(0);
		derivative->row(3) += IIderiv.row(0);
		derivative->row(3) += IIderiv.row(2);
	}
	if (hessian)
	{
		(*hessian)[0] += IIhess[0];
		(*hessian)[0] += IIhess[1];
		(*hessian)[1] += IIhess[0];
		(*hessian)[2] += IIhess[0];
		(*hessian)[3] += IIhess[0];
		(*hessian)[3] += IIhess[2];
	}
	return result;
}

int MidedgeAverageFormulation::numExtraDOFs() const
{
	return 0;
}

void MidedgeAverageFormulation::initializeExtraDOFs(Eigen::VectorXd& extraDOFs, const MeshConnectivity& mesh, const Eigen::MatrixXd& curPos) const
{
	extraDOFs.resize(0);
}
