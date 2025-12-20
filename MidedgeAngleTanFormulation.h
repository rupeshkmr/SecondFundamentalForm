#ifndef MIDEDGEANGLETANFORMULATION_H
#define MIDEDGEANGLETANFORMULATION_H

#include "SecondFundamentalFormDiscretization.h"

/*
 * Second fundamental form based on rotating the averaged face normals across edges by an addition per-edge angle.
 * Uses the tan discretization of curvature, which diverges for collapsed hinges
 */
class MidedgeAngleTanFormulation : public SecondFundamentalFormDiscretization
{
public:
	virtual int numExtraDOFs() const;

	virtual void initializeExtraDOFs(Eigen::VectorXd& extraDOFs, const MeshConnectivity& mesh, const Eigen::MatrixXd& curPos) const;

	virtual Eigen::Matrix2d secondFundamentalForm(
	    const MeshConnectivity& mesh,
	    const Eigen::MatrixXd& curPos,
	    const Eigen::VectorXd& extraDOFs,
	    int face,
	    Eigen::MatrixXd* derivative, // F(face, i), then the three vertices opposite F(face,i), then the thetas on oppositeEdge(face,i)
	    std::vector<Eigen::MatrixXd>* hessian) const;
};

/* Eigen::Matrix2d secondFundamentalFormNew(
    const MeshConnectivity& mesh,
    const Eigen::MatrixXd& curPos,
    const Eigen::VectorXd& extraDOFs,
    int face,
    Eigen::Matrix<Real, 4, 18>* derivative,
    Eigen::Matrix<Real, 4, 18 * 18>* hessian) const override { throw "Not IMPL"; } */

void testSecondFundamentalFormEntries(const Eigen::MatrixXd& V, const Eigen::MatrixXi& F);
#endif
